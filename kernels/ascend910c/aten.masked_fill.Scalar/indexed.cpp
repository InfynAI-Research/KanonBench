#include "kernel_operator.h"

using namespace AscendC;

template <typename Word>
__aicore__ inline void IndexedFill(GM_ADDR input, GM_ADDR mask, GM_ADDR output,
                                  int64_t count, uint64_t fill, int64_t rank,
                                  const int64_t *localMeta, GM_ADDR metadata) {
    auto source = reinterpret_cast<__gm__ Word *>(input);
    auto result = reinterpret_cast<__gm__ Word *>(output);
    auto remote = reinterpret_cast<__gm__ int64_t *>(metadata);
    int64_t blocks = GetBlockNum();
    int64_t block = GetBlockIdx();
    int64_t chunk = (count - 1) / blocks + 1;
    chunk = (chunk + 63) & ~63LL;
    int64_t first = block * chunk;
    int64_t last = first + chunk < count ? first + chunk : count;
    Word replacement = static_cast<Word>(fill);
    for (int64_t index = first; index < last; ++index) {
        int64_t remaining = index;
        int64_t inputOffset = 0;
        int64_t maskOffset = 0;
        for (int64_t axis = rank - 1; axis >= 0; --axis) {
            int64_t pos = axis * 3;
            int64_t size = rank <= 4 ? localMeta[pos] : remote[pos];
            int64_t inputStride = rank <= 4 ? localMeta[pos + 1] : remote[pos + 1];
            int64_t maskStride = rank <= 4 ? localMeta[pos + 2] : remote[pos + 2];
            int64_t coordinate = remaining % size;
            remaining /= size;
            inputOffset += coordinate * inputStride;
            maskOffset += coordinate * maskStride;
        }
        result[index] = mask[maskOffset] != 0 ? replacement : source[inputOffset];
    }
}

extern "C" __global__ __aicore__ void masked_indexed(
    GM_ADDR input, GM_ADDR mask, GM_ADDR output, GM_ADDR metadata,
    int64_t count, uint64_t fill, int64_t bytes, int64_t rank,
    int64_t size0, int64_t input0, int64_t mask0,
    int64_t size1, int64_t input1, int64_t mask1,
    int64_t size2, int64_t input2, int64_t mask2,
    int64_t size3, int64_t input3, int64_t mask3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int64_t localMeta[12] = {size0, input0, mask0, size1, input1, mask1,
                             size2, input2, mask2, size3, input3, mask3};
    if (bytes == 1) {
        IndexedFill<uint8_t>(input, mask, output, count, fill, rank, localMeta, metadata);
    } else if (bytes == 2) {
        IndexedFill<uint16_t>(input, mask, output, count, fill, rank, localMeta, metadata);
    } else if (bytes == 4) {
        IndexedFill<uint32_t>(input, mask, output, count, fill, rank, localMeta, metadata);
    } else {
        IndexedFill<uint64_t>(input, mask, output, count, fill, rank, localMeta, metadata);
    }
}
