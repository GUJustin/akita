// Each SIMD group accumulates sparse monomial products into its own ring.
// Threadgroup atomics resolve overlapping terms without global contention.
namespace akita {
struct OneHotFoldParams {
    ulong prefix_rows;
    uint positions, columns, blocks_per_column, first_block, chunks, ring_dimension;
};
struct OneHotFoldTerm { ushort position; short coefficient; };

template <bool NATIVE>
kernel void akita_k16_sparse_fold(
    device const typename OneHotStorage<NATIVE>::Row* hot_rows [[buffer(0)]],
    device const OneHotFoldTerm* terms [[buffer(1)]],
    device int* output [[buffer(2)]],
    constant OneHotFoldParams& p [[buffer(3)]],
    device const uint2* ranges [[buffer(4)]],
    device const uint* offsets [[buffer(5)]],
    device const typename OneHotStorage<NATIVE>::Metadata* descriptors [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    threadgroup metal::atomic_int partials[8 * 512];
    for (uint i = tid; i < 8 * 512; i += 256)
        metal::atomic_store_explicit(&partials[i], 0, metal::memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint lane = tid & 31u, simdgroup = tid >> 5u;
    uint position = group / p.chunks, chunk = group % p.chunks;
    uint2 range = ranges[chunk];
    uint rings = (range.y - range.x) * p.columns;
    for (uint ring = simdgroup; ring < rings; ring += 8u) {
        uint block = range.x + ring / p.columns;
        uint column = ring % p.columns;
        ulong row = 32ul * (ulong(block - p.first_block) * p.positions + position) + lane;
        uint hot = row < p.prefix_rows ? OneHotStorage<NATIVE>::digit(hot_rows, descriptors, row, column, p.columns) : 255u;
        if (hot == 255u) continue;
        uint challenge = column * p.blocks_per_column + block;
        uint exponent = 16u * lane + hot;
        for (uint i = offsets[challenge]; i < offsets[challenge + 1u]; ++i) {
            OneHotFoldTerm term = terms[i];
            uint target = exponent + uint(term.position);
            int value = int(term.coefficient);
            if (target >= 512u) value = -value;
            metal::atomic_fetch_add_explicit(&partials[simdgroup * 512u + (target & 511u)], value, metal::memory_order_relaxed);
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint coefficient = tid; coefficient < 512u; coefficient += 256u) {
        int sum = 0;
        for (uint producer = 0; producer < 8u; ++producer)
            sum += metal::atomic_load_explicit(&partials[producer * 512u + coefficient], metal::memory_order_relaxed);
        output[group * 512u + coefficient] += sum;
    }
}

// Forward-port of donor akita_fp128_d512_decompose_fold's streamed sparse
// tasks. Native columns and canonical chunk windows replace padded capacity;
// per-row masks distinguish selected zero from an absent selector.
[[host_name("akita_k256_sparse_fold")]]
kernel void akita_k256_sparse_fold(
    device const uchar* hot_rows [[buffer(0)]],
    device const OneHotFoldTerm* terms [[buffer(1)]],
    device int* output [[buffer(2)]],
    constant OneHotFoldParams& p [[buffer(3)]],
    device const uint2* ranges [[buffer(4)]],
    device const uint* offsets [[buffer(5)]],
    device const ulong* zero_masks [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]) {
    threadgroup metal::atomic_int sums[512];
    for (uint i = tid; i < p.ring_dimension; i += 256u)
        metal::atomic_store_explicit(&sums[i], 0, metal::memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint position = group / p.chunks, chunk = group % p.chunks;
    uint2 range = ranges[chunk];
    // D128 has two ring positions per physical row; D512 has two rows
    // per ring. Clamp using field extents before any selector or mask load.
    ulong active_rings = (p.prefix_rows * 256ul + p.ring_dimension - 1ul) / p.ring_dimension;
    ulong active_blocks = active_rings > position
        ? (active_rings - position + p.positions - 1ul) / p.positions : 0ul;
    uint active_end = p.first_block + uint(active_blocks);
    range.y = metal::max(range.x, metal::min(range.y, active_end));
    uint rows_per_ring = metal::max(1u, p.ring_dimension / 256u);
    ulong tasks = ulong(range.y - range.x) * p.columns * rows_per_ring;
    for (ulong task = tid; task < tasks; task += 256ul) {
        uint row_part = uint(task % rows_per_ring);
        ulong ring_task = task / rows_per_ring;
        uint column = uint(ring_task % p.columns);
        uint block = range.x + uint(ring_task / p.columns);
        ulong ring = ulong(block - p.first_block) * p.positions + position;
        ulong row = (ring * p.ring_dimension) / 256ul + row_part;
        if (row >= p.prefix_rows) continue;
        uint hot = hot_rows[row * p.columns + column];
        if (hot == 0 && ((zero_masks[row] >> column) & 1ul) == 0) continue;
        if (p.ring_dimension == 128u && (hot >> 7u) != uint(ring & 1ul)) continue;
        uint challenge = column * p.blocks_per_column + block;
        uint exponent = (256u * row_part + hot) & (p.ring_dimension - 1u);
        for (uint i = offsets[challenge]; i < offsets[challenge + 1u]; ++i) {
            OneHotFoldTerm term = terms[i];
            uint target = exponent + uint(term.position);
            int value = int(term.coefficient);
            if (target >= p.ring_dimension) value = -value;
            metal::atomic_fetch_add_explicit(&sums[target & (p.ring_dimension - 1u)], value, metal::memory_order_relaxed);
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.ring_dimension; i += 256u)
        output[group * p.ring_dimension + i] += metal::atomic_load_explicit(&sums[i], metal::memory_order_relaxed);
}
} // namespace akita
