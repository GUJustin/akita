// Base-field coefficient packing. Each lane owns a coefficient; nearby lanes
// compare the same compact selector against the sixteen possible hot values.
namespace akita {
struct OneHotPackingParams {
    ulong prefix_rows;
    uint positions, columns, blocks_per_column, subring;
    uint tiles, local_block, output_block, logical_rings;
    uint ring_dimension, padding;
};

template <uint C, bool NATIVE>
kernel void akita_onehot_packing_gather(
    device const typename OneHotStorage<NATIVE>::Row* hot [[buffer(0)]],
    device const jolt::Fp128<C>* weights [[buffer(1)]],
    device jolt::Fp128<C>* partials [[buffer(2)]],
    constant OneHotPackingParams& p [[buffer(3)]],
    device const typename OneHotStorage<NATIVE>::Metadata* descriptors [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    using F = jolt::Fp128<C>;
    uint coefficient = index % 512;
    uint tile = (index / 512) % p.tiles;
    uint column = index / (512 * p.tiles);
    if (column >= p.columns) return;
    uint begin = tile * 1024;
    uint end = metal::min(p.positions, begin + 1024);
    uint row_offset = coefficient / 16, digit = coefficient % 16;
    F sum = F::zero();
    for (uint position = begin; position < end; position++) {
        ulong ring = ulong(p.local_block) * p.positions + position;
        ulong row = ring * 32 + row_offset;
        if (ring >= p.logical_rings || row >= p.prefix_rows) break;
        if (OneHotStorage<NATIVE>::digit(hot, descriptors, row, column, p.columns) == digit)
            sum = sum + weights[position];
    }
    // Complete write, including zero/omitted source suffixes.
    partials[index] = sum;
}

template <uint C>
kernel void akita_onehot_packing_combine(
    device const jolt::Fp128<C>* partials [[buffer(0)]],
    device const jolt::Fp128<C>* weights [[buffer(1)]],
    device jolt::Fp128<C>* output [[buffer(2)]],
    constant OneHotPackingParams& p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    using F = jolt::Fp128<C>;
    uint subring_coefficient = index % p.subring, column = index / p.subring;
    if (column >= p.columns) return;
    uint stride = 512 / p.subring;
    F packed = F::zero();
    for (uint low = 0; low < stride; low++) {
        uint coefficient = subring_coefficient * stride + low;
        F sum = F::zero();
        for (uint tile = 0; tile < p.tiles; tile++)
            sum = sum + partials[(column * p.tiles + tile) * 512 + coefficient];
        packed = packed + sum * weights[low];
    }
    output[(ulong(column) * p.blocks_per_column + p.output_block) * p.subring + subring_coefficient] = packed;
}
} // namespace akita

namespace akita {
// The same canonical tensor-product weights, prepared once for the four low
// coefficients of a D512/S128 packing bucket. No trace data is materialized.
template <uint C>
kernel void akita_onehot_packing_weights(
    device const jolt::Fp128<C>* positions [[buffer(0)]],
    device const jolt::Fp128<C>* packing [[buffer(1)]],
    device jolt::Fp128<C>* combined [[buffer(2)]],
    constant uint2& shape [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    uint position = index / shape.y, low = index % shape.y;
    if (position < shape.x) combined[index] = positions[position] * packing[low];
}

template <uint C, bool NATIVE>
kernel void akita_onehot_packing_bins(
    device const typename OneHotStorage<NATIVE>::Row* hot [[buffer(0)]],
    device const jolt::Fp128<C>* combined [[buffer(1)]],
    device jolt::Fp128<C>* partials [[buffer(2)]],
    constant OneHotPackingParams& p [[buffer(3)]],
    device const typename OneHotStorage<NATIVE>::Metadata* descriptors [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    using F = jolt::Fp128<C>;
    uint row_offset = index % 32;
    uint tile = (index / 32) % p.tiles;
    uint column = index / (32 * p.tiles);
    if (column >= p.columns) return;
    F bins[4] = {F::zero(), F::zero(), F::zero(), F::zero()};
    uint begin = tile * 1024, end = metal::min(p.positions, begin + 1024);
    for (uint position = begin; position < end; position++) {
        ulong ring = ulong(p.local_block) * p.positions + position;
        ulong row = ring * 32 + row_offset;
        if (ring >= p.logical_rings || row >= p.prefix_rows) break;
        uint digit = OneHotStorage<NATIVE>::digit(hot, descriptors, row, column, p.columns);
        if (digit < 16) {
            uint bin = digit >> 2;
            bins[bin] = bins[bin] + combined[ulong(position) * 4 + (digit & 3)];
        }
    }
    ulong base = (ulong(column) * p.tiles + tile) * 128 + row_offset * 4;
    for (uint bin = 0; bin < 4; bin++) partials[base + bin] = bins[bin];
}

template <uint C>
kernel void akita_onehot_packing_bins_combine(
    device const jolt::Fp128<C>* partials [[buffer(0)]],
    device jolt::Fp128<C>* output [[buffer(1)]],
    constant OneHotPackingParams& p [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    using F = jolt::Fp128<C>;
    uint coefficient = index % 128, column = index / 128;
    if (column >= p.columns) return;
    F sum = F::zero();
    for (uint tile = 0; tile < p.tiles; tile++)
        sum = sum + partials[(ulong(column) * p.tiles + tile) * 128 + coefficient];
    output[(ulong(column) * p.blocks_per_column + p.output_block) * 128 + coefficient] = sum;
}
} // namespace akita

namespace akita {
// Donor packed-onehot row-driven coefficient packing: each present selector
// contributes once, rather than comparing it against every possible digit.
// Native zero-selection masks replace the donor's factored presence mask.
template <uint C>
kernel void akita_k256_packing_partials(
    device const uchar* hot [[buffer(0)]],
    device const jolt::Fp128<C>* weights [[buffer(1)]],
    device jolt::Fp128<C>* partials [[buffer(2)]],
    device const ulong* zero_masks [[buffer(3)]],
    constant OneHotPackingParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    using F = jolt::Fp128<C>;
    threadgroup metal::atomic_int digits[256 * 8];
    for (uint digit = tid; digit < p.subring * 8u; digit += 256u)
        metal::atomic_store_explicit(&digits[digit], 0, metal::memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint column = group / p.tiles, tile = group % p.tiles;
    ulong block_start = ulong(p.local_block) * p.positions * p.ring_dimension / 256ul;
    ulong begin = block_start + ulong(tile) * 32768ul;
    ulong end = metal::min(block_start + ulong(p.positions) * p.ring_dimension / 256ul, begin + 32768ul);
    end = metal::min(end, metal::min(p.prefix_rows, (ulong(p.logical_rings) * p.ring_dimension + 255ul) / 256ul));
    uint stride = p.ring_dimension / p.subring;
    for (ulong row = begin + tid; row < end; row += 256ul) {
        uint selected = hot[row * p.columns + column];
        if (selected == 0 && ((zero_masks[row] >> column) & 1ul) == 0) continue;
        ulong field = (row - block_start) * 256ul + selected;
        uint position = uint(field / p.ring_dimension), coefficient = uint(field % p.ring_dimension);
        if (ulong(p.local_block) * p.positions + position >= p.logical_rings) continue;
        uint bucket = coefficient / stride, low = coefficient % stride;
        F weight = weights[ulong(position) * stride + low];
        for (uint limb = 0; limb < 4u; limb++) {
            metal::atomic_fetch_add_explicit(&digits[bucket * 8u + 2u * limb],
                int(weight.limb[limb] & 65535u), metal::memory_order_relaxed);
            metal::atomic_fetch_add_explicit(&digits[bucket * 8u + 2u * limb + 1u],
                int(weight.limb[limb] >> 16u), metal::memory_order_relaxed);
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid < p.subring) {
        // Each digit <=32768*65535=2^31-2^15. Carry <=32767 gives
        // u <=2^47-1 at each limb. The exact sum fits five 32-bit words;
        // the shared field accumulator owns modular reduction.
        jolt::fp128_detail::Words<8> words;
        for (uint i = 0; i < 8u; i++) words[i] = 0;
        ulong carry = 0;
        for (uint limb = 0; limb < 4u; limb++) {
            uint lo = uint(metal::atomic_load_explicit(&digits[tid * 8u + 2u * limb], metal::memory_order_relaxed));
            uint hi = uint(metal::atomic_load_explicit(&digits[tid * 8u + 2u * limb + 1u], metal::memory_order_relaxed));
            ulong value = ulong(lo) + (ulong(hi) << 16) + carry;
            words[limb] = uint(value);
            carry = value >> 32;
        }
        words[4] = uint(carry);
        auto sum = jolt::Fp128Accumulator<C>::zero();
        sum.add_words(words);
        partials[(ulong(column) * p.tiles + tile) * p.subring + tid] = sum.reduce();
    }
}

template <uint C>
kernel void akita_k256_packing_reduce(
    device const jolt::Fp128<C>* partials [[buffer(0)]],
    device jolt::Fp128<C>* output [[buffer(1)]],
    constant OneHotPackingParams& p [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    using F = jolt::Fp128<C>;
    uint coefficient = index % p.subring, column = index / p.subring;
    if (column >= p.columns) return;
    F sum = F::zero();
    for (uint tile = 0; tile < p.tiles; tile++)
        sum = sum + partials[(ulong(column) * p.tiles + tile) * p.subring + coefficient];
    output[(ulong(column) * p.blocks_per_column + p.output_block) * p.subring + coefficient] = sum;
}
} // namespace akita
