// NativeK16Column validates the word, mode and nibble shift on the host.
// A Low56 descriptor never selects a nibble from the unrelated high byte.
namespace akita {
inline uint onehot_native_digit(device const ulong4* rows,
                               device const uint2* descriptors,
                               ulong row, uint column) {
    uint2 descriptor = descriptors[column];
    ulong word = rows[row][descriptor.x & 3u];
    if ((descriptor.x & 4u) != 0)
        return word == 0 ? 255u : uint((word - 1) >> descriptor.y) & 15u;
    uint digit = uint(word >> descriptor.y) & 15u;
    return digit == 0 ? 255u : digit;
}
template <bool NATIVE> struct OneHotStorage;
template <> struct OneHotStorage<false> {
    using Row = uchar;
    using Metadata = uchar;
    static uint digit(device const Row* rows, device const Metadata*,
                      ulong row, ulong column, uint stride) {
        return rows[row * stride + column];
    }
};
template <> struct OneHotStorage<true> {
    using Row = ulong4;
    using Metadata = uint2;
    static uint digit(device const Row* rows, device const Metadata* descriptors,
                      ulong row, ulong column, uint) {
        return onehot_native_digit(rows, descriptors, row, uint(column));
    }
};
} // namespace akita
