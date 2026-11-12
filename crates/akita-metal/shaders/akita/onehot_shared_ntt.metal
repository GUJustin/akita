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
    // Four SIMD groups own disjoint sets of sixteen bins per lane (8 KiB).
    // Each lane initializes, updates and reads only its own words, so there
    // are no cross-lane consumers and no additional barrier is needed.
    threadgroup uint bins[2048];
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
                for (uint v = 0; v < 16; v++) bins[bin_base + v * 32] = 0;
                // All lanes reach every broadcast. Only live input lanes load a
                // selector; the uniform loop requests exactly those lanes.
                for (uint row = 0; row < present; row++) {
                    uint digit = metal::simd_broadcast(local_digit, row);
                    if (digit != 255) {
                        uint root = tables[(digit * 32 + row) * 32 + lane];
                        uint offset = bin_base + digit * 32;
                        bins[offset] = uint(csubp(prime, int(bins[offset] + root)));
                    }
                }
                for (uint v = 0; v < 16; v++) a[v] = bins[bin_base + v * 32];
                onehot_ntt16(a, prime, tables + 16384, tables + 16392, MODULUS);
                for (uint v = 0; v < 16; v++) {
                    uint rev = ((v & 1) << 3) | ((v & 2) << 1) | ((v & 4) >> 1) | ((v & 8) >> 3);
                    if (rev > v) { uint tmp = a[v]; a[v] = a[rev]; a[rev] = tmp; }
                }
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
