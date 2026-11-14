namespace akita_dense {
using namespace metal;
// Commitment rows of bit-packed signed digits: the dense kernels' two-prime
// product with the block geometry in a buffer, so one kernel set serves every
// width. A window holds `window_blocks` blocks of `width` rings.
struct PackedParams {
    // Rings per block and matrix columns; even.
    uint width;
    // Matrix rows times the five key digits.
    uint key_rows;
    // A multiple of four.
    uint window_blocks;
    uint bit_width;
    // The window's first digit and the first digit past the stored ones;
    // later digits are zero.
    ulong first_digit;
    ulong end_digit;
    // Bit of the storage buffer that holds digit zero.
    ulong first_bit;
};
// Digit `index` of little-endian two's complement fields of `bits` bits. The
// buffer extends one byte past the last field.
inline int packed_digit(device const uchar *storage, ulong first_bit, ulong index, uint bits) {
    ulong bit = first_bit + index * bits;
    uint word = uint(storage[bit / 8]) | (uint(storage[bit / 8 + 1]) << 8);
    uint sign = 1u << (bits - 1);
    uint raw = (word >> uint(bit % 8)) & (2 * sign - 1);
    return int(raw ^ sign) - int(sign);
}
[[host_name("akita_packed_key")]]
kernel void
akita_packed_key(device const ulong2 *fields [[buffer(0)]], device int *out [[buffer(1)]],
                 device const akita::NttPrime *primes [[buffer(2)]],
                 device const int *tables [[buffer(3)]], device atomic_uint *error [[buffer(4)]],
                 constant PackedParams &p [[buffer(5)]],
                 uint group [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int a[1024];
    uint pairs = p.width / 2;
    uint col = (group % pairs) * 2, row = (group / pairs) % p.key_rows,
         prime = group / (pairs * p.key_rows);
    auto q = primes[prime];
    for (uint t = 0; t < 2; t++)
        for (uint k = lane; k < 512; k += 256)
            a[t * 512 + k] = extract_digit(
                fields[(ulong(row / 5) * p.width + col + t) * 512 + k], row % 5, 26, error);
    auto f = akita::PlainForward<512>::load(tables + prime * 7 * 512, lane);
    f.apply<2>(a, q, lane);
    for (uint t = 0; t < 2; t++)
        for (uint k = lane; k < 512; k += 256)
            out[((ulong(prime) * p.key_rows + row) * p.width + col + t) * 512 + k] =
                akita::normalize(q, a[t * 512 + k]);
}
[[host_name("akita_packed_source")]]
kernel void
akita_packed_source(device const uchar *storage [[buffer(0)]], device int *out [[buffer(1)]],
                    device const akita::NttPrime *primes [[buffer(2)]],
                    device const int *tables [[buffer(3)]],
                    constant PackedParams &p [[buffer(4)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int a[1024];
    uint pairs = p.width / 2;
    uint col = (group % pairs) * 2, block = (group / pairs) % p.window_blocks,
         prime = group / (pairs * p.window_blocks);
    auto q = primes[prime];
    for (uint t = 0; t < 2; t++)
        for (uint k = lane; k < 512; k += 256) {
            ulong digit = p.first_digit + (ulong(block) * p.width + col + t) * 512 + k;
            a[t * 512 + k] =
                digit < p.end_digit ? packed_digit(storage, p.first_bit, digit, p.bit_width) : 0;
        }
    auto f = akita::PlainForward<512>::load(tables + prime * 7 * 512, lane);
    f.apply<2>(a, q, lane);
    for (uint t = 0; t < 2; t++)
        for (uint k = lane; k < 512; k += 256)
            out[((ulong(prime) * p.window_blocks + block) * p.width + col + t) * 512 + k] =
                akita::normalize(q, a[t * 512 + k]);
}
[[host_name("akita_packed_matvec")]]
kernel void akita_packed_matvec(device const int *rhs [[buffer(0)]],
                                device const int *key [[buffer(1)]],
                                device int *partial [[buffer(2)]],
                                device const akita::NttPrime *primes [[buffer(3)]],
                                constant PackedParams &p [[buffer(4)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    uint quads = p.window_blocks / 4;
    uint row = group % p.key_rows, part = (group / p.key_rows) % PARTS,
         first = ((group / (p.key_rows * PARTS)) % quads) * 4,
         prime = group / (p.key_rows * PARTS * quads);
    auto q = primes[prime];
    uint span = (p.width + PARTS - 1) / PARTS;
    uint start = min(part * span, p.width), end = min(start + span, p.width);
    for (uint coeff = lane; coeff < 512; coeff += 256) {
        uint acc[4] = {0, 0, 0, 0};
        for (uint c = start; c < end; c += 6) {
            ulong sum[4] = {0, 0, 0, 0};
            for (uint j = c; j < min(c + 6, end); j++) {
                uint a = uint(akita::normalize(
                    q, key[((ulong(prime) * p.key_rows + row) * p.width + j) * 512 + coeff]));
                for (uint b = 0; b < 4; b++)
                    sum[b] += ulong(a) *
                              uint(rhs[((ulong(prime) * p.window_blocks + first + b) * p.width + j) *
                                           512 +
                                       coeff]);
            }
            for (uint b = 0; b < 4; b++) {
                uint v = acc[b] + dot_reduce(sum[b], q);
                acc[b] = select(v, v - uint(q.p), v >= uint(q.p));
            }
        }
        for (uint b = 0; b < 4; b++)
            partial[(((ulong(prime) * p.window_blocks + first + b) * p.key_rows + row) * PARTS +
                     part) *
                        512 +
                    coeff] = int(acc[b]);
    }
}
[[host_name("akita_packed_inverse")]]
kernel void akita_packed_inverse(device const int *partial [[buffer(0)]],
                                 device int *out [[buffer(1)]],
                                 device const akita::NttPrime *primes [[buffer(2)]],
                                 device const int *tables [[buffer(3)]],
                                 constant PackedParams &p [[buffer(4)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int a[512];
    uint row = group % p.key_rows, block = (group / p.key_rows) % p.window_blocks,
         prime = group / (p.key_rows * p.window_blocks);
    auto q = primes[prime];
    ulong base = (ulong(prime) * p.window_blocks + block) * p.key_rows + row;
    for (uint coeff = lane; coeff < 512; coeff += 256) {
        int acc = 0;
        for (uint part = 0; part < PARTS; part++)
            acc = akita::reduce_range(q, acc + partial[(base * PARTS + part) * 512 + coeff]);
        a[coeff] = acc;
    }
    akita::inverse_negacyclic<512>(a, q, tables + prime * 7 * 512, lane);
    for (uint coeff = lane; coeff < 512; coeff += 256)
        out[base * 512 + coeff] = akita::to_canonical(q, a[coeff]);
}

} // namespace akita_dense
