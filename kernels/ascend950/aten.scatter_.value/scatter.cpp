#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void store_value(GM_ADDR destination, int64_t offset, uint32_t width,
                                   uint64_t low, uint64_t high) {
    if (width == 1) {
        reinterpret_cast<__gm__ uint8_t *>(destination)[offset] = static_cast<uint8_t>(low);
    } else if (width == 2) {
        reinterpret_cast<__gm__ uint16_t *>(destination)[offset] = static_cast<uint16_t>(low);
    } else if (width == 4) {
        reinterpret_cast<__gm__ uint32_t *>(destination)[offset] = static_cast<uint32_t>(low);
    } else if (width == 8) {
        reinterpret_cast<__gm__ uint64_t *>(destination)[offset] = low;
    } else {
        auto words = reinterpret_cast<__gm__ uint64_t *>(destination);
        words[2 * offset] = low;
        words[2 * offset + 1] = high;
    }
}

extern "C" __global__ __aicore__ void scatter_strided(
    GM_ADDR destination, GM_ADDR indices, GM_ADDR metadata, int64_t lines,
    int64_t axisLength, int64_t axisDestinationStride, int64_t axisIndexStride,
    int64_t dimensions, uint32_t indexWidth, uint32_t width, uint64_t low, uint64_t high,
    int64_t size0, int64_t dest0, int64_t index0,
    int64_t size1, int64_t dest1, int64_t index1,
    int64_t size2, int64_t dest2, int64_t index2) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t localMeta[9] = {size0, dest0, index0, size1, dest1, index1, size2, dest2, index2};
    auto globalMeta = reinterpret_cast<__gm__ int64_t *>(metadata);
    for (int64_t line = GetBlockIdx(); line < lines; line += GetBlockNum()) {
        int64_t remaining = line;
        int64_t destinationBase = 0;
        int64_t indexBase = 0;
        for (int64_t dimension = 0; dimension < dimensions; ++dimension) {
            const int64_t position = 3 * dimension;
            const int64_t extent = dimensions <= 3 ? localMeta[position] : globalMeta[position];
            const int64_t destinationStride = dimensions <= 3 ? localMeta[position + 1] : globalMeta[position + 1];
            const int64_t indexStride = dimensions <= 3 ? localMeta[position + 2] : globalMeta[position + 2];
            const int64_t coordinate = remaining % extent;
            remaining /= extent;
            destinationBase += coordinate * destinationStride;
            indexBase += coordinate * indexStride;
        }
        for (int64_t position = 0; position < axisLength; ++position) {
            const int64_t indexOffset = indexBase + position * axisIndexStride;
            const int64_t selected = indexWidth == 8
                ? reinterpret_cast<__gm__ int64_t *>(indices)[indexOffset]
                : static_cast<int64_t>(reinterpret_cast<__gm__ int32_t *>(indices)[indexOffset]);
            store_value(destination, destinationBase + selected * axisDestinationStride, width, low, high);
        }
    }
    GlobalTensor<uint8_t> target;
    target.SetGlobalBuffer(destination);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(target);
}
