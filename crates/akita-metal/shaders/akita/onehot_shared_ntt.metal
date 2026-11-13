namespace akita {
// Canonical uint spectra, not the balanced-byte representation used by TensorOps.
// A SIMD group owns one source ring/position and stores consecutive frequencies.
template <uint MODULUS, bool NATIVE>
kernel void akita_onehot_shared_source(
    device const typename OneHotStorage<NATIVE>::Row* hot [[buffer(0)]],
    device const typename OneHotStorage<NATIVE>::Metadata* kinds [[buffer(1)]],
    device const uint* tables [[buffer(2)]],
    device const OneHotLimbSource* sources [[buffer(3)]],
    device const uint* source_for_ring [[buffer(4)]],
    device uint* spectra [[buffer(5)]],
    constant OneHotLimbParams& p [[buffer(6)]],
    uint index [[thread_position_in_grid]]) {
    uint lane = index % 32, task = index / 32;
    uint ring = task % p.rings;
    uint position_in_part = (task / p.rings) % p.reconstruction_positions;
    uint part = task / (p.rings * p.reconstruction_positions);
    if (part >= p.parts) return;
    uint position = (p.first_chunk + part) * p.reconstruction_positions + position_in_part;
    OneHotLimbSource source = sources[source_for_ring[ring]];
    uint block = ring - source.first_ring; // admission requires rank one
    ulong first = (ulong(block) * p.positions + position) * 32;
    ulong live = metal::min(source.chunks, source.fields / 16);
    uint a[16] = {};
    // Four SIMD groups own disjoint 512-word output transposes (8 KiB).
    // The two-lane mixed path uses a separate 256-word histogram per SIMD
    // group (4 KiB): each lane owns eight bins at one root class. Histogram
    // words have no cross-lane consumers. A SIMD barrier publishes the full
    // transpose before the final coalesced reads.
    threadgroup uint bins[2048];
    threadgroup uint histogram[1024];
    uint bin_base = ((index / 32) % 4) * 512 + lane;
    NttPrime prime = p.prime;
    prime.p = int(MODULUS);
    if (position < p.positions && first < live) {
        uint present = uint(metal::min(32ul, live - first));
        uint local_digit = 255;
        uint kind;
        if constexpr (NATIVE) {
            if (lane < present)
                local_digit = OneHotStorage<NATIVE>::digit(hot, kinds, first + lane,
                                                          source.hot_offset, source.hot_stride);
            uint minimum = metal::simd_min(local_digit);
            uint maximum = metal::simd_max(local_digit);
            kind = minimum == 255 ? 255 :
                (present == 32 && minimum == maximum ? minimum : 254);
        } else {
            kind = kinds[source.hot_offset + (first / 32) * source.hot_stride];
        }
        if (kind < 16) {
            for (uint v = 0; v < 16; v++)
                a[v] = tables[17936 + kind * 512 + v * 32 + lane];
        } else if (kind != 255) {
            if constexpr (!NATIVE) {
                if (lane < present)
                    local_digit = OneHotStorage<NATIVE>::digit(hot, kinds, first + lane,
                                                              source.hot_offset, source.hot_stride);
            }
            uint mask = uint(metal::simd_ballot(local_digit != 255).operator unsigned long());
            // Direct evaluation avoids the NTT for sparse nonempty blocks.
            // The final table stores all 1024 powers of the odd-root generator.
            if (metal::popcount(mask) <= 3) {
                while (mask != 0) {
                    uint row = metal::ctz(mask);
                    uint digit = metal::simd_broadcast(local_digit, row);
                    uint exponent = row * 16 + digit;
                    for (uint v = 0; v < 16; v++) {
                        uint frequency = v * 32 + lane;
                        uint root = tables[26128 + (((2 * frequency + 1) * exponent) & 1023)];
                        a[v] = uint(csubp(prime, int(a[v] + root)));
                    }
                    mask &= mask - 1;
                }
            } else {
                // Split bins by parity between adjacent lanes. Reuse the four
                // selector bitplanes across sixteen root classes per lane,
                // then the other sixteen. Register butterflies handle the
                // first three NTT stages; the final stage crosses each pair.
                uint low_bin = lane & 1u;
                uint support = mask;
                uint plane0 = uint(metal::simd_ballot((local_digit & 1u) != 0).operator unsigned long());
                support &= (low_bin & 1u) != 0 ? plane0 : ~plane0;
                uint plane1 = uint(metal::simd_ballot((local_digit & 2u) != 0).operator unsigned long());
                uint plane2 = uint(metal::simd_ballot((local_digit & 4u) != 0).operator unsigned long());
                uint plane3 = uint(metal::simd_ballot((local_digit & 8u) != 0).operator unsigned long());
                uint histogram_base = ((index / 32) % 4) * 256 + lane;
                for (uint pair = 0; pair < 2; pair++) {
                    uint root_class = pair * 16 + lane / 2;
                    for (uint v = 0; v < 8; v++) histogram[histogram_base + v * 32] = 0;
                    uint remaining = support;
                    while (remaining != 0) {
                        uint row = metal::ctz(remaining);
                        uint digit = low_bin;
                        digit |= ((plane1 >> row) & 1u) << 1;
                        digit |= ((plane2 >> row) & 1u) << 2;
                        digit |= ((plane3 >> row) & 1u) << 3;
                        uint offset = histogram_base + (digit / 2) * 32;
                        uint root = tables[(digit * 32 + row) * 32 + root_class];
                        histogram[offset] = uint(csubp(prime, int(histogram[offset] + root)));
                        remaining &= remaining - 1;
                    }
                    uint a0 = histogram[histogram_base + 0];
                    uint a1 = histogram[histogram_base + 32];
                    uint a2 = histogram[histogram_base + 64];
                    uint a3 = histogram[histogram_base + 96];
                    uint a4 = histogram[histogram_base + 128];
                    uint a5 = histogram[histogram_base + 160];
                    uint a6 = histogram[histogram_base + 192];
                    uint a7 = histogram[histogram_base + 224];
                    uint two_p = 2 * MODULUS;
                    {
                        uint x = a0, y = a4;
                        uint twiddle = (low_bin + 0) * 1;
                        a0 = x + y;
                        uint difference = x + MODULUS - y;
                        a4 = twiddle == 0 ? difference : shoup_mul(difference, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS);
                    }
                    {
                        uint x = a1, y = a5;
                        uint twiddle = (low_bin + 2) * 1;
                        a1 = x + y;
                        uint difference = x + MODULUS - y;
                        a5 = twiddle == 0 ? difference : shoup_mul(difference, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS);
                    }
                    {
                        uint x = a2, y = a6;
                        uint twiddle = (low_bin + 4) * 1;
                        a2 = x + y;
                        uint difference = x + MODULUS - y;
                        a6 = twiddle == 0 ? difference : shoup_mul(difference, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS);
                    }
                    {
                        uint x = a3, y = a7;
                        uint twiddle = (low_bin + 6) * 1;
                        a3 = x + y;
                        uint difference = x + MODULUS - y;
                        a7 = twiddle == 0 ? difference : shoup_mul(difference, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS);
                    }
                    {
                        uint x = a0, y = a2;
                        uint twiddle = (low_bin + 0) * 2;
                        a0 = lazy_add(x, y, two_p);
                        uint difference = x + two_p - y;
                        a2 = twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint x = a1, y = a3;
                        uint twiddle = (low_bin + 2) * 2;
                        a1 = lazy_add(x, y, two_p);
                        uint difference = x + two_p - y;
                        a3 = twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint x = a4, y = a6;
                        uint twiddle = (low_bin + 0) * 2;
                        a4 = lazy_add(x, y, two_p);
                        uint difference = x + two_p - y;
                        a6 = twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint x = a5, y = a7;
                        uint twiddle = (low_bin + 2) * 2;
                        a5 = lazy_add(x, y, two_p);
                        uint difference = x + two_p - y;
                        a7 = twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint x = a0, y = a1;
                        uint twiddle = (low_bin + 0) * 4;
                        a0 = lazy_add(x, y, two_p);
                        uint difference = x + two_p - y;
                        a1 = twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint x = a2, y = a3;
                        uint twiddle = (low_bin + 0) * 4;
                        a2 = lazy_add(x, y, two_p);
                        uint difference = x + two_p - y;
                        a3 = twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint x = a4, y = a5;
                        uint twiddle = (low_bin + 0) * 4;
                        a4 = lazy_add(x, y, two_p);
                        uint difference = x + two_p - y;
                        a5 = twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint x = a6, y = a7;
                        uint twiddle = (low_bin + 0) * 4;
                        a6 = lazy_add(x, y, two_p);
                        uint difference = x + two_p - y;
                        a7 = twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint other = metal::simd_shuffle_xor(a0, ushort(1));
                        bool upper = (low_bin & 1u) != 0;
                        uint x = upper ? other : a0, y = upper ? a0 : other;
                        uint twiddle = (low_bin & 0u) * 8;
                        uint difference = x + two_p - y;
                        a0 = !upper ? lazy_add(x, y, two_p) : twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint other = metal::simd_shuffle_xor(a1, ushort(1));
                        bool upper = (low_bin & 1u) != 0;
                        uint x = upper ? other : a1, y = upper ? a1 : other;
                        uint twiddle = (low_bin & 0u) * 8;
                        uint difference = x + two_p - y;
                        a1 = !upper ? lazy_add(x, y, two_p) : twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint other = metal::simd_shuffle_xor(a2, ushort(1));
                        bool upper = (low_bin & 1u) != 0;
                        uint x = upper ? other : a2, y = upper ? a2 : other;
                        uint twiddle = (low_bin & 0u) * 8;
                        uint difference = x + two_p - y;
                        a2 = !upper ? lazy_add(x, y, two_p) : twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint other = metal::simd_shuffle_xor(a3, ushort(1));
                        bool upper = (low_bin & 1u) != 0;
                        uint x = upper ? other : a3, y = upper ? a3 : other;
                        uint twiddle = (low_bin & 0u) * 8;
                        uint difference = x + two_p - y;
                        a3 = !upper ? lazy_add(x, y, two_p) : twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint other = metal::simd_shuffle_xor(a4, ushort(1));
                        bool upper = (low_bin & 1u) != 0;
                        uint x = upper ? other : a4, y = upper ? a4 : other;
                        uint twiddle = (low_bin & 0u) * 8;
                        uint difference = x + two_p - y;
                        a4 = !upper ? lazy_add(x, y, two_p) : twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint other = metal::simd_shuffle_xor(a5, ushort(1));
                        bool upper = (low_bin & 1u) != 0;
                        uint x = upper ? other : a5, y = upper ? a5 : other;
                        uint twiddle = (low_bin & 0u) * 8;
                        uint difference = x + two_p - y;
                        a5 = !upper ? lazy_add(x, y, two_p) : twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint other = metal::simd_shuffle_xor(a6, ushort(1));
                        bool upper = (low_bin & 1u) != 0;
                        uint x = upper ? other : a6, y = upper ? a6 : other;
                        uint twiddle = (low_bin & 0u) * 8;
                        uint difference = x + two_p - y;
                        a6 = !upper ? lazy_add(x, y, two_p) : twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint other = metal::simd_shuffle_xor(a7, ushort(1));
                        bool upper = (low_bin & 1u) != 0;
                        uint x = upper ? other : a7, y = upper ? a7 : other;
                        uint twiddle = (low_bin & 0u) * 8;
                        uint difference = x + two_p - y;
                        a7 = !upper ? lazy_add(x, y, two_p) : twiddle == 0 ? metal::select(difference, difference - two_p, difference >= two_p) : lazy_sub_mul(x, y, tables[16384 + twiddle], tables[16392 + twiddle], MODULUS, two_p);
                    }
                    {
                        uint bin = low_bin + 0;
                        uint rev = ((bin & 1) << 3) | ((bin & 2) << 1) | ((bin & 4) >> 1) | ((bin & 8) >> 3);
                        bins[((index / 32) % 4) * 512 + rev * 32 + root_class] = uint(csubp(prime, int(a0)));
                    }
                    {
                        uint bin = low_bin + 2;
                        uint rev = ((bin & 1) << 3) | ((bin & 2) << 1) | ((bin & 4) >> 1) | ((bin & 8) >> 3);
                        bins[((index / 32) % 4) * 512 + rev * 32 + root_class] = uint(csubp(prime, int(a1)));
                    }
                    {
                        uint bin = low_bin + 4;
                        uint rev = ((bin & 1) << 3) | ((bin & 2) << 1) | ((bin & 4) >> 1) | ((bin & 8) >> 3);
                        bins[((index / 32) % 4) * 512 + rev * 32 + root_class] = uint(csubp(prime, int(a2)));
                    }
                    {
                        uint bin = low_bin + 6;
                        uint rev = ((bin & 1) << 3) | ((bin & 2) << 1) | ((bin & 4) >> 1) | ((bin & 8) >> 3);
                        bins[((index / 32) % 4) * 512 + rev * 32 + root_class] = uint(csubp(prime, int(a3)));
                    }
                    {
                        uint bin = low_bin + 8;
                        uint rev = ((bin & 1) << 3) | ((bin & 2) << 1) | ((bin & 4) >> 1) | ((bin & 8) >> 3);
                        bins[((index / 32) % 4) * 512 + rev * 32 + root_class] = uint(csubp(prime, int(a4)));
                    }
                    {
                        uint bin = low_bin + 10;
                        uint rev = ((bin & 1) << 3) | ((bin & 2) << 1) | ((bin & 4) >> 1) | ((bin & 8) >> 3);
                        bins[((index / 32) % 4) * 512 + rev * 32 + root_class] = uint(csubp(prime, int(a5)));
                    }
                    {
                        uint bin = low_bin + 12;
                        uint rev = ((bin & 1) << 3) | ((bin & 2) << 1) | ((bin & 4) >> 1) | ((bin & 8) >> 3);
                        bins[((index / 32) % 4) * 512 + rev * 32 + root_class] = uint(csubp(prime, int(a6)));
                    }
                    {
                        uint bin = low_bin + 14;
                        uint rev = ((bin & 1) << 3) | ((bin & 2) << 1) | ((bin & 4) >> 1) | ((bin & 8) >> 3);
                        bins[((index / 32) % 4) * 512 + rev * 32 + root_class] = uint(csubp(prime, int(a7)));
                    }
                }
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                for (uint v = 0; v < 16; v++) a[v] = bins[bin_base + v * 32];
            }
        }
    }
    // All allocated slots are written, including the final span's zero suffix.
    for (uint v = 0; v < 16; v++) {
        uint frequency = v * 32 + lane;
        ulong out = (((ulong(part) * 8 + frequency / 64) * p.reconstruction_positions
            + position_in_part) * p.rings + ring) * 64 + frequency % 64;
        spectra[out] = a[v];
    }
}

template <uint MODULUS, uint DOT_BATCH>
kernel void akita_onehot_shared_dot(
    device const uint* spectra [[buffer(0)]],
    device const uint* key [[buffer(1)]],
    device uint* residues [[buffer(2)]],
    constant OneHotLimbParams& p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    static_assert(DOT_BATCH == 6, "the shared tile has six key positions");
    uint tiles = (p.rings + 15) / 16;
    uint tile = group % tiles, frequency_tile = (group / tiles) % 16;
    uint part = group / (tiles * 16);
    uint ring = tile * 16 + tid / 32, lane = tid % 32;
    uint begin = (p.first_chunk + part) * p.reconstruction_positions;
    uint end = metal::min(p.positions, begin + p.reconstruction_positions);
    NttPrime prime = p.prime;
    prime.p = int(MODULUS);
    // 6 KiB; 12 KiB with validation doubling.
    threadgroup uint key_tile[6 * 8 * 32];
    uint acc[8] = {};
    for (uint first = begin; first < end; first += DOT_BATCH) {
        for (uint i = tid; i < 6 * 8 * 32; i += 512) {
            uint position = first + i / 256;
            uint limb = (i / 32) % 8, frequency = frequency_tile * 32 + i % 32;
            key_tile[i] = position < end
                ? key[ulong(position) * 4096 + limb * 512 + frequency] : 0;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (ring < p.rings) {
            uint frequency = frequency_tile * 32 + lane;
            uint source[6] = {};
            for (uint r = 0; r < DOT_BATCH; r++) if (first + r < end) {
                ulong offset = (((ulong(part) * 8 + frequency / 64) * p.reconstruction_positions
                    + first - begin + r) * p.rings + ring) * 64 + frequency % 64;
                source[r] = spectra[offset];
            }
            for (uint limb = 0; limb < 8; limb++) {
                ulong sum = 0;
                for (uint r = 0; r < DOT_BATCH; r++)
                    sum += ulong(key_tile[(r * 8 + limb) * 32 + lane]) * source[r];
                uint value = onehot_limb_dot_reduce(sum, prime, MODULUS);
                acc[limb] = uint(csubp(prime, int(acc[limb] + value)));
            }
        }
        // Inactive rounded output tasks still synchronize before tile reuse.
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (ring < p.rings) {
        for (uint limb = 0; limb < 8; limb++)
            residues[((ulong(part) * p.rings + ring) * 8 + limb) * 512
                + frequency_tile * 32 + lane] = acc[limb];
    }
}

template <uint C, uint MODULUS>
kernel void akita_onehot_shared_inverse(
    device const uint* residues [[buffer(0)]],
    device const uint* tables [[buffer(1)]],
    device jolt::Fp128<C>* partials [[buffer(2)]],
    constant OneHotLimbParams& p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint work[4096];
    for (uint i = tid; i < 4096; i += 256)
        work[(i / 512) * 512 + (metal::reverse_bits(i % 512) >> 23)] = residues[ulong(group) * 4096 + i];
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    onehot_limb_inverse<C, MODULUS>(work, tables, partials, p, group, tid);
}
} // namespace akita
