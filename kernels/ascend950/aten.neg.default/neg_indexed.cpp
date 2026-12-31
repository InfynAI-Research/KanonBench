#include "kernel_operator.h"

using namespace AscendC;

struct IndexLayout {
    int64_t rank;
    int64_t local[8];
    __gm__ int64_t* extra;

    __aicore__ inline int64_t Offset(int64_t index) const {
        if (rank == 1) return index * local[1];
        int64_t offset = 0;
        for (int64_t axis = 0; axis < rank; ++axis) {
            const int64_t size = axis < 4 ? local[2 * axis] : extra[2 * axis];
            const int64_t stride = axis < 4 ? local[2 * axis + 1] : extra[2 * axis + 1];
            offset += (index % size) * stride;
            index /= size;
        }
        return offset;
    }
};

template <typename Word, bool floating, bool complexValue = false>
__aicore__ inline void NegateIndexed(GM_ADDR source, GM_ADDR destination, const IndexLayout& layout,
                                     int64_t begin, int64_t end, uint32_t flags) {
    auto input = (__gm__ Word*)source;
    auto output = (__gm__ Word*)destination;
    constexpr Word sign = static_cast<Word>(uint64_t(1) << (sizeof(Word) * 8 - 1));
    constexpr int64_t components = complexValue ? 2 : 1;
    const bool negate = (flags & 1) == 0;
    const Word realMask = negate ? sign : 0;
    const Word imagMask = (negate != ((flags & 2) != 0)) ? sign : 0;
    for (int64_t index = begin; index < end; ++index) {
        const int64_t src = layout.Offset(index) * components;
        const int64_t dst = index * components;
        const Word value = input[src];
        if constexpr (floating) {
            output[dst] = value ^ realMask;
            if constexpr (complexValue) output[dst + 1] = input[src + 1] ^ imagMask;
        } else {
            output[dst] = negate ? static_cast<Word>(Word(0) - value) : value;
        }
    }
}

extern "C" __global__ __aicore__ void neg_indexed(
    GM_ADDR source, GM_ADDR destination, GM_ADDR metadata, int64_t count, int64_t rank,
    uint32_t kind, uint32_t flags, int64_t size0, int64_t stride0, int64_t size1, int64_t stride1,
    int64_t size2, int64_t stride2, int64_t size3, int64_t stride3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const IndexLayout layout{rank, {size0, stride0, size1, stride1, size2, stride2, size3, stride3},
                             (__gm__ int64_t*)metadata};
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t groups = 1 + (count - 1) / 256;
    const int64_t begin = (groups * core / cores) * 256;
    const int64_t end = core + 1 == cores ? count : (groups * (core + 1) / cores) * 256;
    switch (kind) {
        case 0: NegateIndexed<uint8_t, false>(source, destination, layout, begin, end, flags); break;
        case 1: NegateIndexed<uint16_t, false>(source, destination, layout, begin, end, flags); break;
        case 2: NegateIndexed<uint32_t, false>(source, destination, layout, begin, end, flags); break;
        case 3: NegateIndexed<uint64_t, false>(source, destination, layout, begin, end, flags); break;
        case 4: NegateIndexed<uint16_t, true>(source, destination, layout, begin, end, flags); break;
        case 5: NegateIndexed<uint32_t, true>(source, destination, layout, begin, end, flags); break;
        case 6: NegateIndexed<uint64_t, true>(source, destination, layout, begin, end, flags); break;
        case 7: NegateIndexed<uint16_t, true, true>(source, destination, layout, begin, end, flags); break;
        case 8: NegateIndexed<uint32_t, true, true>(source, destination, layout, begin, end, flags); break;
        case 9: NegateIndexed<uint64_t, true, true>(source, destination, layout, begin, end, flags); break;
    }
}
