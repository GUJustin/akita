// Donor radix26 panels over typed K256 sources and the current raw key.
// All schedules use 10 KiB tiles. D256 allows thirty signed inputs between
// normalizations; D128/D512 retain their sixteen-input interval.
namespace akita {
struct OneHotPanelParams {
    ulong prefix_rows;
    uint positions, columns, blocks, streams, output_coefficients, rank;
};
struct K256Radix26Accumulator { int4 d0, d1, d2, d3, d4; };

inline K256Radix26Accumulator k256_radix26_zero() {
    K256Radix26Accumulator a;
    a.d0 = a.d1 = a.d2 = a.d3 = a.d4 = int4(0);
    return a;
}

template <uint C, uint MAX_INPUTS = 16>
inline void k256_radix26_normalize(thread K256Radix26Accumulator& a) {
    constexpr int mask = (1 << 26) - 1;
    constexpr int correction_low = int(C & uint(mask));
    constexpr int correction_high = int(C >> 26u);
    constexpr ulong carry_bound = ulong(MAX_INPUTS) + 1ul;
    static_assert(MAX_INPUTS > 0u && MAX_INPUTS <= 30u, "at most thirty signed inputs");
    static_assert((carry_bound + 1ul) * ulong(mask) < (1ul << 31u),
        "radix26 intermediates fit i32");
    // Write H=MAX_INPUTS+1 and B=2^26. The first chain has carries in
    // [-H,H]. Fold 2^128 = C using C's two base-B digits, then carry again:
    // d0..d3 return to [0,B), and d4 to [-1,2^24]. The low correction is
    // bounded by (H+1)*(B-1); the other correction adds at most 63*H.
    // These and the next MAX_INPUTS signed inputs fit i32 for MAX_INPUTS<=30.
    int4 carry = a.d0 >> 26;
    a.d0 &= int4(mask); a.d1 += carry;
    carry = a.d1 >> 26;
    a.d1 &= int4(mask); a.d2 += carry;
    carry = a.d2 >> 26;
    a.d2 &= int4(mask); a.d3 += carry;
    carry = a.d3 >> 26;
    a.d3 &= int4(mask); a.d4 += carry;
    int4 high = a.d4 >> 24;
    a.d4 &= int4((1 << 24) - 1);
    a.d0 += high * int4(correction_low);
    a.d1 += high * int4(correction_high);
    carry = a.d0 >> 26;
    a.d0 &= int4(mask); a.d1 += carry;
    carry = a.d1 >> 26;
    a.d1 &= int4(mask); a.d2 += carry;
    carry = a.d2 >> 26;
    a.d2 &= int4(mask); a.d3 += carry;
    carry = a.d3 >> 26;
    a.d3 &= int4(mask); a.d4 += carry;
}

inline int4 k256_radix26_gather(threadgroup const uint* matrix, uint plane_stride, uint digit, uint4 sources) {
    uint base = digit * plane_stride;
    return int4(matrix[base + sources[0]], matrix[base + sources[1]],
        matrix[base + sources[2]], matrix[base + sources[3]]);
}

template <int Sign>
inline void k256_radix26_accumulate(
    thread K256Radix26Accumulator& a, threadgroup const uint* matrix,
    uint plane_stride, uint4 sources, bool4 positive) {
    static_assert(Sign == -1 || Sign == 0 || Sign == 1, "constant or coefficient-wise sign");
    int4 sign = Sign == 0 ? metal::select(int4(-1), int4(1), positive) : int4(Sign);
    a.d0 += sign * k256_radix26_gather(matrix, plane_stride, 0u, sources);
    a.d1 += sign * k256_radix26_gather(matrix, plane_stride, 1u, sources);
    a.d2 += sign * k256_radix26_gather(matrix, plane_stride, 2u, sources);
    a.d3 += sign * k256_radix26_gather(matrix, plane_stride, 3u, sources);
    a.d4 += sign * k256_radix26_gather(matrix, plane_stride, 4u, sources);
}

inline void k256_radix26_pair(
    thread K256Radix26Accumulator& a, thread K256Radix26Accumulator& b,
    threadgroup const uint* matrix, uint lane, uint band, uint hot, bool odd_row) {
    uint4 coefficients = uint4(lane, lane + 32u, lane + 64u, lane + 96u) + uint4(band * 256u);
    uint4 upper = coefficients + uint4(128u);
    if (band == 0u && odd_row) {
        uint4 shift = uint4(256u - hot);
        k256_radix26_accumulate<-1>(a, matrix, 512u, coefficients + shift, bool4(false));
        k256_radix26_accumulate<-1>(b, matrix, 512u, upper + shift, bool4(false));
    } else if (band == 1u && !odd_row) {
        uint4 shift = uint4(hot);
        k256_radix26_accumulate<1>(a, matrix, 512u, coefficients - shift, bool4(true));
        k256_radix26_accumulate<1>(b, matrix, 512u, upper - shift, bool4(true));
    } else {
        uint4 shift = uint4((odd_row ? 256u : 0u) + hot);
        k256_radix26_accumulate<0>(a, matrix, 512u, (coefficients - shift) & uint4(511u), coefficients >= shift);
        k256_radix26_accumulate<0>(b, matrix, 512u, (upper - shift) & uint4(511u), upper >= shift);
    }
}

template <uint C>
inline jolt::Fp128<C> k256_radix26_reduce(K256Radix26Accumulator a, uint component) {
    using F = jolt::Fp128<C>;
    constexpr int mask = (1 << 26) - 1;
    int d0 = a.d0[component];
    int d1 = a.d1[component] + (d0 >> 26); d0 &= mask;
    int d2 = a.d2[component] + (d1 >> 26); d1 &= mask;
    int d3 = a.d3[component] + (d2 >> 26); d2 &= mask;
    int d4 = a.d4[component] + (d3 >> 26); d3 &= mask;
    uint4 words(uint(d0) | (uint(d1) << 26u),
        (uint(d1) >> 6u) | (uint(d2) << 20u),
        (uint(d2) >> 12u) | (uint(d3) << 14u),
        (uint(d3) >> 18u) | (uint(d4) << 8u));
    F value{jolt::fp128_detail::fold2_canonicalize<C>(words, 0ul)};
    // Preserve the signed quotient above bit128, including a negative tail.
    return value + F::from_i64(long(d4 >> 24) * long(C));
}

inline void k256_radix26_load(threadgroup uint* digits, uint index, uint4 value) {
    constexpr uint mask26 = (1u << 26u) - 1u;
    digits[index] = value.x & mask26;
    digits[512u + index] = ((value.x >> 26u) | (value.y << 6u)) & mask26;
    digits[1024u + index] = ((value.y >> 20u) | (value.z << 12u)) & mask26;
    digits[1536u + index] = ((value.z >> 14u) | (value.w << 18u)) & mask26;
    digits[2048u + index] = value.w >> 8u;
}

template <uint C>
kernel void akita_k256_panel_radix26(
    device const jolt::Fp128<C>* matrix [[buffer(0)]],
    device const uchar* hot [[buffer(1)]],
    device jolt::Fp128<C>* partials [[buffer(2)]],
    constant OneHotPanelParams& p [[buffer(3)]],
    device const ulong* zero_masks [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    threadgroup uint digits[2560];
    uint band = group / (p.streams * 16u);
    uint stream = group % p.streams, part = (group / p.streams) % 16u;
    uint lane = tid & 31u, task = stream * 16u + (tid >> 5u);
    bool active = task < p.columns * p.blocks;
    uint block = task / p.columns, column = task % p.columns;
    uint per_part = p.positions / 16u;
    ulong matrix_cursor = ulong(part) * per_part * 512ul;
    K256Radix26Accumulator a = k256_radix26_zero(), b = k256_radix26_zero();
    for (uint tile = 0u; tile < per_part; tile++) {
        // Exactly512 threads initialize all five planes before any gather.
        uint4 value = matrix[matrix_cursor + tid].limb;
        k256_radix26_load(digits, tid, value);
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        uint local_hot = 0u; bool selected = false;
        if (active && lane < 2u) {
            ulong row = (ulong(block) * p.positions + ulong(part) * per_part + tile) * 2ul + lane;
            if (row < p.prefix_rows) {
                local_hot = uint(hot[row * p.columns + column]);
                selected = local_hot != 0u || ((zero_masks[row] >> column) & 1ul) != 0ul;
            }
        }
        uint selected_mask = uint(metal::simd_ballot(selected).operator unsigned long());
        while (selected_mask != 0u) {
            uint source = metal::ctz(selected_mask);
            uint selected_hot = metal::simd_shuffle(local_hot, source);
            k256_radix26_pair(a, b, digits, lane, band, selected_hot, source != 0u);
            selected_mask &= selected_mask - 1u;
        }
        if ((tile & 7u) == 7u) {
            k256_radix26_normalize<C>(a);
            k256_radix26_normalize<C>(b);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        matrix_cursor += 512ul;
    }
    if (active) {
        uint start = part * p.output_coefficients + (column * p.blocks + block) * 512u + band * 256u + lane;
        for (uint component = 0u; component < 4u; component++) {
            partials[start + component * 32u] = k256_radix26_reduce<C>(a, component);
            partials[start + 128u + component * 32u] = k256_radix26_reduce<C>(b, component);
        }
    }
}
// Two rows choose one of the four degree128 positions in this tile.
inline void k256_d128_task(
    thread K256Radix26Accumulator& accumulator, threadgroup const uint* digits,
    device const uchar* hot, device const ulong* zero_masks,
    constant OneHotPanelParams& p, ulong first_row, uint column, uint lane) {
    uint local_hot = 0u;
    bool selected = false;
    if (lane < 2u && first_row + lane < p.prefix_rows) {
        ulong row = first_row + lane;
        local_hot = uint(hot[row * p.columns + column]);
        selected = local_hot != 0u || ((zero_masks[row] >> column) & 1ul) != 0ul;
    }
    uint selected_mask = uint(metal::simd_ballot(selected).operator unsigned long());
    uint4 coefficients(lane, lane + 32u, lane + 64u, lane + 96u);
    while (selected_mask != 0u) {
        uint row = metal::ctz(selected_mask);
        uint digit = metal::simd_shuffle(local_hot, row);
        uint position = 2u * row + (digit >> 7u);
        uint4 shift(digit & 127u);
        k256_radix26_accumulate<0>(accumulator, digits, 512u,
            uint4(position * 128u) + ((coefficients - shift) & uint4(127u)), coefficients >= shift);
        selected_mask &= selected_mask - 1u;
    }
}

template <uint C>
inline void k256_d128_store(
    device jolt::Fp128<C>* partials, K256Radix26Accumulator accumulator,
    constant OneHotPanelParams& p, uint task, uint rank_row, uint part, uint lane) {
    uint block = task / p.columns, column = task % p.columns;
    uint base = part * p.output_coefficients
        + ((column * p.blocks + block) * p.rank + rank_row) * 128u + lane;
    for (uint component = 0u; component < 4u; component++)
        partials[base + component * 32u] = k256_radix26_reduce<C>(accumulator, component);
}

// Four-position donor tile and two tasks per SIMD; the rank is a grid axis,
// not the donor's historical rank3 assumption. All 512 lanes reach barriers.
template <uint C>
kernel void akita_k256_panel_d128_radix26(
    device const jolt::Fp128<C>* matrix [[buffer(0)]],
    device const uchar* hot [[buffer(1)]],
    device jolt::Fp128<C>* partials [[buffer(2)]],
    constant OneHotPanelParams& p [[buffer(3)]],
    device const ulong* zero_masks [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    threadgroup uint digits[2560];
    uint stream = group % p.streams;
    uint part = (group / p.streams) % 16u;
    uint rank_row = group / (p.streams * 16u);
    uint lane = tid & 31u;
    uint task0 = stream * 32u + (tid >> 5u) * 2u;
    uint task1 = task0 + 1u;
    uint tasks = p.columns * p.blocks;
    bool active0 = task0 < tasks, active1 = task1 < tasks;
    uint per_part = p.positions / 16u;
    ulong first_position = ulong(part) * per_part;
    ulong matrix_cursor = (ulong(rank_row) * p.positions + first_position) * 128ul;
    K256Radix26Accumulator a = k256_radix26_zero(), b = k256_radix26_zero();
    for (uint tile = 0u; tile < per_part / 4u; tile++) {
        if (tid < 512u) {
            uint4 value = matrix[matrix_cursor + tid].limb;
            k256_radix26_load(digits, tid, value);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        ulong tile_row = first_position / 2ul + ulong(tile) * 2ul;
        if (active0) k256_d128_task(a, digits, hot, zero_masks, p,
            ulong(task0 / p.columns) * (p.positions / 2u) + tile_row, task0 % p.columns, lane);
        if (active1) k256_d128_task(b, digits, hot, zero_masks, p,
            ulong(task1 / p.columns) * (p.positions / 2u) + tile_row, task1 % p.columns, lane);
        if ((tile & 7u) == 7u) {
            k256_radix26_normalize<C>(a);
            k256_radix26_normalize<C>(b);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        matrix_cursor += 512ul;
    }
    if (active0) k256_d128_store<C>(partials, a, p, task0, rank_row, part, lane);
    if (active1) k256_d128_store<C>(partials, b, p, task1, rank_row, part, lane);
}

// One D256 task per SIMD, with two four-coefficient accumulators per lane.
// TASKS=32 uses 1024 threads; the capability fallback uses 16 tasks/512 threads.
// Both load the same two-position 10 KiB tile and normalize <=30 monomials.
template <uint C, uint TASKS>
kernel void akita_k256_panel_d256_radix26(
    device const jolt::Fp128<C>* matrix [[buffer(0)]],
    device const uchar* hot [[buffer(1)]],
    device jolt::Fp128<C>* partials [[buffer(2)]],
    constant OneHotPanelParams& p [[buffer(3)]],
    device const ulong* zero_masks [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    threadgroup uint digits[2560];
    uint stream = group % p.streams;
    uint part = (group / p.streams) % 16u;
    uint rank_row = group / (p.streams * 16u);
    uint lane = tid & 31u, task = stream * TASKS + (tid >> 5u);
    bool active = task < p.columns * p.blocks;
    uint block = task / p.columns, column = task % p.columns;
    uint per_part = p.positions / 16u;
    ulong first_position = ulong(part) * per_part;
    ulong matrix_cursor = (ulong(rank_row) * p.positions + first_position) * 256ul;
    uint4 lower(lane, lane + 32u, lane + 64u, lane + 96u);
    uint4 upper = lower + uint4(128u);
    K256Radix26Accumulator a = k256_radix26_zero(), b = k256_radix26_zero();
    // Each tile adds at most two monomials to either accumulator. Fifteen
    // tiles stay within the thirty-input proof; sixteen tiles would not.
    uint until_normalize = 15u;
    for (uint tile = 0u; tile < per_part / 2u; tile++) {
        // All 512 words are written once, including when the group has 1024 lanes.
        if (tid < 512u) k256_radix26_load(digits, tid, matrix[matrix_cursor + tid].limb);
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        uint digit = 0u; bool selected = false;
        if (active && lane < 2u) {
            ulong row = ulong(block) * p.positions + first_position + ulong(tile) * 2ul + lane;
            if (row < p.prefix_rows) {
                digit = uint(hot[row * p.columns + column]);
                selected = digit != 0u || ((zero_masks[row] >> column) & 1ul) != 0ul;
            }
        }
        uint selected_mask = uint(metal::simd_ballot(selected).operator unsigned long());
        while (selected_mask != 0u) {
            uint source = metal::ctz(selected_mask);
            uint4 shift(metal::simd_shuffle(digit, source));
            uint4 offset(source * 256u);
            k256_radix26_accumulate<0>(a, digits, 512u,
                offset + ((lower - shift) & uint4(255u)), lower >= shift);
            k256_radix26_accumulate<0>(b, digits, 512u,
                offset + ((upper - shift) & uint4(255u)), upper >= shift);
            selected_mask &= selected_mask - 1u;
        }
        until_normalize -= 1u;
        if (until_normalize == 0u) {
            k256_radix26_normalize<C, 30u>(a);
            k256_radix26_normalize<C, 30u>(b);
            until_normalize = 15u;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        matrix_cursor += 512ul;
    }
    if (active) {
        uint base = part * p.output_coefficients
            + ((column * p.blocks + block) * p.rank + rank_row) * 256u + lane;
        for (uint component = 0u; component < 4u; component++) {
            partials[base + component * 32u] = k256_radix26_reduce<C>(a, component);
            partials[base + 128u + component * 32u] = k256_radix26_reduce<C>(b, component);
        }
    }
}

template <uint C>
kernel void akita_k256_panel_reduce(
    device const jolt::Fp128<C>* partials [[buffer(0)]],
    device jolt::Fp128<C>* output [[buffer(1)]],
    constant OneHotPanelParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.output_coefficients) return;
    auto value = jolt::Fp128<C>::zero();
    for (uint part = 0u; part < 16u; part++)
        value = value + partials[ulong(part) * p.output_coefficients + i];
    output[i] = value;
}
} // namespace akita
