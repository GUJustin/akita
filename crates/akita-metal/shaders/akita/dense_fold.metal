#include <metal_stdlib>
using namespace metal;
// akita/mont.h is prepended by the runtime library builder.
namespace akita_dense_fold {
constant uint D=512, DIGITS=5;
struct Params { akita::NttPrime q; uint blocks;uint positions;uint first_block; };
inline uint mul(akita::NttPrime q,uint a,uint b){return uint(akita::normalize(q,akita::mont_mul(q,int(a),int(b))));}
inline uint add(uint a,uint b,uint p){uint s=a+b;return s>=p?s-p:s;}
inline uint sub(uint a,uint b,uint p){return a>=b?a-b:a+p-b;}
inline uint reverse9(uint k){return reverse_bits(k)>>23;}
inline void fft(threadgroup uint *a,device const uint *roots,akita::NttPrime q,uint lane,uint planes){
 for(uint len=2;len<=512;len<<=1){
  uint half_len=len/2,block=lane/half_len,j=lane%half_len,i=block*len+j,w=roots[(512/len)*j];
  for(uint d=0;d<planes;d++){uint base=d*512,u=a[base+i],v=mul(q,a[base+i+half_len],w);a[base+i]=add(u,v,uint(q.p));a[base+i+half_len]=sub(u,v,uint(q.p));}
  threadgroup_barrier(mem_flags::mem_threadgroup);
 }
}
[[host_name("akita_dense_fold_forward")]] kernel void akita_dense_fold_forward(device const ulong2 *source [[buffer(0)]],device uint *cache [[buffer(1)]],device const uint *twist [[buffer(2)]],device const uint *roots [[buffer(3)]],constant Params &p [[buffer(4)]],device atomic_uint *error [[buffer(5)]],uint ring [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
 threadgroup uint a[D*DIGITS];
 for(uint k=lane;k<D;k+=256){
  ulong2 x=source[ulong(ring)*D+k];ulong lo=x.x,hi=x.y;constexpr ulong C=0x6a23801ful;
  bool negative=hi>0x7ffffffffffffffful||(hi==0x7ffffffffffffffful&&lo>(0ul-(C+1)/2));
  if(negative){ulong old=lo;lo+=C;hi+=ulong(lo<old);}long top=long(hi);
  for(uint d=0;d<DIGITS;d++){
   uint digit=uint(lo)&16383,carry=uint(digit>=8192);int centered=int(digit)-int(carry*16384);
   uint canonical=centered<0?uint(int(p.q.p)+centered):uint(centered);
   a[d*D+reverse9(k)]=mul(p.q,mul(p.q,canonical,uint(p.q.montsq)),twist[k]);
   lo=(lo>>14)|(ulong(top)<<50);top>>=14;ulong old=lo;lo+=carry;top+=long(lo<old);
  }
  if(lo!=0||top!=0)atomic_store_explicit(error,1u,memory_order_relaxed);
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);fft(a,roots,p.q,lane,DIGITS);
 for(uint k=lane;k<D;k+=256)for(uint d=0;d<DIGITS;d++)cache[(ulong(ring)*DIGITS+d)*D+k]=a[d*D+k];
}
[[host_name("akita_dense_fold_accumulate")]] kernel void akita_dense_fold_accumulate(device const uint *cache [[buffer(0)]],device const uint *challenge [[buffer(1)]],device uint *folded [[buffer(2)]],constant Params &p [[buffer(3)]],uint tid [[thread_position_in_grid]]){
 uint n=p.positions*DIGITS*D;if(tid>=n)return;uint f=tid%D,d=(tid/D)%DIGITS,pos=tid/(D*DIGITS),sum=0;
 for(uint b=0;b<p.blocks;b++)sum=add(sum,mul(p.q,cache[((ulong(b)*p.positions+pos)*DIGITS+d)*D+f],challenge[(b+p.first_block)*D+f]),uint(p.q.p));
 folded[tid]=p.first_block?add(folded[tid],sum,uint(p.q.p)):sum;
}
[[host_name("akita_dense_fold_inverse")]] kernel void akita_dense_fold_inverse(device const uint *folded [[buffer(0)]],device int *output [[buffer(1)]],device const uint *untwist [[buffer(2)]],device const uint *inverse_roots [[buffer(3)]],constant Params &p [[buffer(4)]],uint ring [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
 threadgroup uint a[D];for(uint k=lane;k<D;k+=256)a[reverse9(k)]=folded[ring*D+k];
 threadgroup_barrier(mem_flags::mem_threadgroup);fft(a,inverse_roots,p.q,lane,1);
 for(uint k=lane;k<D;k+=256){uint v=mul(p.q,a[k],untwist[k]);v=mul(p.q,v,1u);output[ring*D+k]=v>uint(p.q.p)/2?int(v)-p.q.p:int(v);}
}

} // namespace akita_dense_fold
