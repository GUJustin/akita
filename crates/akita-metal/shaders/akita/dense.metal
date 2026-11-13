namespace akita_dense {
using namespace metal;
constant uint WIDTH = 2560, DEG = 512, BLOCKS = 4, ROWS = 10, PARTS = 8;
inline int extract_digit(ulong2 field, uint index, uint bits, device atomic_uint *error) {
    constexpr ulong C = 0x6a23801ful;
    ulong lo = field.x, high = field.y;
    bool negative =
        high > 0x7ffffffffffffffful || (high == 0x7ffffffffffffffful && lo > (0ul - ((C + 1) / 2)));
    if (negative) {
        ulong before = lo;
        lo += C;
        high += ulong(lo < before);
    }
    long hi = long(high);
    uint base = 1u << bits;
    for (uint d = 0;; d++) {
        uint digit = uint(lo) & (base - 1);
        uint carry = uint(digit >= base / 2);
        lo = (lo >> bits) | (ulong(hi) << (64 - bits));
        hi >>= bits;
        ulong before = lo;
        lo += carry;
        hi += long(lo < before);
        if (d == index) {
            if (index == 4 && (lo != 0 || hi != 0))
                atomic_store_explicit(error, 1u, memory_order_relaxed);
            return int(digit) - int(carry * base);
        }
    }
}
[[host_name("akita_dense_source")]]
kernel void
akita_dense_source(device const ulong2 *rhs [[buffer(0)]], device int *out [[buffer(1)]],
                   device const akita::NttPrime *primes [[buffer(2)]],
                   device const int *tables [[buffer(3)]], device atomic_uint *error [[buffer(4)]],
                   uint group [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int a[1024];
    uint col = (group % 1280) * 2, block = (group / 1280) % 4, prime = group / (1280 * 4);
    auto q = primes[prime];
    for (uint t = 0; t < 2; t++) {
        a[t * 512 + lane] = extract_digit(rhs[(block * 512 + (col + t) / 5) * 512 + lane],
                                          (col + t) % 5, 14, error);
        a[t * 512 + lane + 256] = extract_digit(
            rhs[(block * 512 + (col + t) / 5) * 512 + lane + 256], (col + t) % 5, 14, error);
    }
    auto f = akita::PlainForward<512>::load(tables + prime * 7 * 512, lane);
    f.apply<2>(a, q, lane);
    for (uint t = 0; t < 2; t++)
        for (uint k = lane; k < 512; k += 256)
            out[((prime * BLOCKS + block) * WIDTH + col + t) * 512 + k] =
                akita::normalize(q, a[t * 512 + k]);
}
inline uint dot_reduce(ulong sum, akita::NttPrime q) {
    uint correction = uint(sum) * (0u - uint(q.pinv));
    uint v = uint((sum + ulong(correction) * uint(q.p)) >> 32);
    v = select(v, v - uint(q.p), v >= uint(q.p));
    return select(v, v - uint(q.p), v >= uint(q.p));
}
[[host_name("akita_dense_matvec")]]
kernel void akita_dense_matvec(device const int *rhs [[buffer(0)]],
                               device const int *key [[buffer(1)]],
                               device int *partial [[buffer(2)]],
                               device const akita::NttPrime *primes [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    uint row = group % 10, part = (group / 10) % 8, prime = group / 80;
    auto q = primes[prime];
    uint start = part * (WIDTH / PARTS), end = start + WIDTH / PARTS;
    for (uint coeff = lane; coeff < 512; coeff += 256) {
        uint acc[4] = {0, 0, 0, 0};
        for (uint c = start; c < end; c += 6) {
            ulong sum[4] = {0, 0, 0, 0};
            for (uint j = c; j < min(c + 6, end); j++) {
                uint a = uint(akita::normalize(
                    q, key[(prime * ROWS * WIDTH + row * WIDTH + j) * 512 + coeff]));
                for (uint b = 0; b < 4; b++)
                    sum[b] +=
                        ulong(a) * uint(rhs[((prime * BLOCKS + b) * WIDTH + j) * 512 + coeff]);
            }
            for (uint b = 0; b < 4; b++) {
                uint v = acc[b] + dot_reduce(sum[b], q);
                acc[b] = select(v, v - uint(q.p), v >= uint(q.p));
            }
        }
        for (uint b = 0; b < 4; b++)
            partial[((((prime * BLOCKS + b) * ROWS + row) * PARTS + part) * 512) + coeff] =
                int(acc[b]);
    }
}
[[host_name("akita_dense_inverse")]]
kernel void akita_dense_inverse(device const int *partial [[buffer(0)]],
                                device int *out [[buffer(1)]],
                                device const akita::NttPrime *primes [[buffer(2)]],
                                device const int *tables [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int a[512];
    uint row = group % 10, block = (group / 10) % 4, prime = group / 40;
    auto q = primes[prime];
    for (uint coeff = lane; coeff < 512; coeff += 256) {
        int acc = 0;
        for (uint part = 0; part < PARTS; part++)
            acc = akita::reduce_range(
                q, acc + partial[((((prime * BLOCKS + block) * ROWS + row) * PARTS + part) * 512) +
                                 coeff]);
        a[coeff] = acc;
    }
    akita::inverse_negacyclic<512>(a, q, tables + prime * 7 * 512, lane);
    for (uint coeff = lane; coeff < 512; coeff += 256)
        out[((prime * BLOCKS + block) * ROWS + row) * 512 + coeff] =
            akita::to_canonical(q, a[coeff]);
}

[[host_name("akita_dense_key")]]
kernel void
akita_dense_key(device const ulong2 *fields [[buffer(0)]], device int *out [[buffer(1)]],
                device const akita::NttPrime *primes [[buffer(2)]],
                device const int *tables [[buffer(3)]], device atomic_uint *error [[buffer(4)]],
                uint group [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int a[1024];
    uint col = (group % 1280) * 2, row = (group / 1280) % 10, prime = group / (1280 * 10);
    auto q = primes[prime];
    for (uint t = 0; t < 2; t++)
        for (uint k = lane; k < 512; k += 256)
            a[t * 512 + k] =
                extract_digit(fields[((row / 5) * WIDTH + col + t) * 512 + k], row % 5, 26, error);
    auto f = akita::PlainForward<512>::load(tables + prime * 7 * 512, lane);
    f.apply<2>(a, q, lane);
    for (uint t = 0; t < 2; t++)
        for (uint k = lane; k < 512; k += 256)
            out[((prime * ROWS + row) * WIDTH + col + t) * 512 + k] =
                akita::normalize(q, a[t * 512 + k]);
}

} // namespace akita_dense
