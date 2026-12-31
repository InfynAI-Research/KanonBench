#include "kernel_operator.h"

using namespace AscendC;

namespace {
struct ArgmaxLayout {
    __gm__ int64_t* metadata;
    int64_t rows;
    int64_t length;
    int64_t stride;
    int64_t inner;
    int64_t dimensions;
    int32_t flatten;
    bool negative;

    __aicore__ inline int64_t Decode(int64_t linear) const {
        int64_t offset = 0;
        for (int64_t axis = 0; axis < dimensions; ++axis) {
            int64_t size = metadata[2 * axis];
            offset += (linear % size) * metadata[2 * axis + 1];
            linear /= size;
        }
        return offset;
    }
};

// Construct an unsigned order key directly from the stored bits. NaNs tie above
// positive infinity and both zeros share a key. Signed integer negation wraps
// in the original width, including the most negative representable value.
template <typename Bits, int Fraction, bool Signed>
__aicore__ inline uint64_t OrderKey(Bits raw, bool negative) {
    constexpr uint64_t sign = uint64_t(1) << (8 * sizeof(Bits) - 1);
    if constexpr (Fraction > 0) {
        const uint64_t magnitude = static_cast<uint64_t>(raw) & (sign - 1);
        constexpr uint64_t infinity = sign - (uint64_t(1) << Fraction);
        if (magnitude > infinity) return ~uint64_t(0);
        const bool minus = (static_cast<uint64_t>(raw) & sign) != 0;
        return minus != negative ? sign - magnitude : sign + magnitude;
    } else {
        if (negative) raw = static_cast<Bits>(uint64_t(0) - static_cast<uint64_t>(raw));
        return static_cast<uint64_t>(raw) ^ (Signed ? sign : 0);
    }
}

template <typename Bits, int Fraction, bool Signed>
__aicore__ inline void ReduceRows(GM_ADDR input, GM_ADDR output, const ArgmaxLayout& layout) {
    auto source = reinterpret_cast<__gm__ Bits*>(input);
    auto result = reinterpret_cast<__gm__ int64_t*>(output);
    const int64_t block = GetBlockIdx();
    const int64_t blocks = GetBlockNum();
    const int64_t groups = 1 + (layout.rows - 1) / 64;
    const int64_t begin = (groups * block / blocks) * 64;
    const int64_t end = block + 1 == blocks ? layout.rows : (groups * (block + 1) / blocks) * 64;
    for (int64_t row = begin; row < end; ++row) {
        const int64_t base = layout.dimensions ? layout.Decode(row) :
            (row / layout.inner) * layout.length * layout.inner + row % layout.inner;
        uint64_t best = OrderKey<Bits, Fraction, Signed>(source[base], layout.negative);
        int64_t bestIndex = 0;
        for (int64_t index = 1; index < layout.length; ++index) {
            const int64_t offset = layout.flatten && layout.dimensions ? layout.Decode(index) :
                base + index * layout.stride;
            const uint64_t current = OrderKey<Bits, Fraction, Signed>(source[offset], layout.negative);
            if (current > best) {
                best = current;
                bestIndex = index;
            }
        }
        result[row] = bestIndex;
    }
}
}

extern "C" __global__ __aicore__ void argmax_generic(
    GM_ADDR input, GM_ADDR output, GM_ADDR metadata, int64_t rows, int64_t length,
    int64_t stride, int64_t inner, int64_t dimensions, int32_t mode, int32_t type) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ArgmaxLayout layout{reinterpret_cast<__gm__ int64_t*>(metadata), rows, length, stride, inner, dimensions, mode & 1, (mode & 2) != 0};
    switch (type) {
        case 0: ReduceRows<uint8_t, 0, false>(input, output, layout); break;
        case 1: ReduceRows<uint8_t, 0, true>(input, output, layout); break;
        case 2: ReduceRows<uint16_t, 0, true>(input, output, layout); break;
        case 3: ReduceRows<uint32_t, 0, true>(input, output, layout); break;
        case 4: ReduceRows<uint64_t, 0, true>(input, output, layout); break;
        case 5: ReduceRows<uint16_t, 10, false>(input, output, layout); break;
        case 6: ReduceRows<uint32_t, 23, false>(input, output, layout); break;
        case 15: ReduceRows<uint16_t, 7, false>(input, output, layout); break;
    }
}
