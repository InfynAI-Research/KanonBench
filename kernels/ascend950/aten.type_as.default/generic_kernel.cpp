#include "kernel_operator.h"

using namespace AscendC;

template <typename Value>
__aicore__ inline void StoreValue(GM_ADDR destination, int64_t index, int32_t type, Value value) {
    switch (type) {
        case 0: reinterpret_cast<__gm__ float *>(destination)[index] = static_cast<float>(value); break;
        case 1: reinterpret_cast<__gm__ bfloat16_t *>(destination)[index] = ToBfloat16(static_cast<float>(value)); break;
        case 2: reinterpret_cast<__gm__ half *>(destination)[index] = static_cast<half>(value); break;
        case 4: reinterpret_cast<__gm__ int64_t *>(destination)[index] = static_cast<int64_t>(value); break;
        case 5: reinterpret_cast<__gm__ int32_t *>(destination)[index] = static_cast<int32_t>(value); break;
        case 6: reinterpret_cast<__gm__ int16_t *>(destination)[index] = static_cast<int16_t>(value); break;
        case 7: reinterpret_cast<__gm__ int8_t *>(destination)[index] = static_cast<int8_t>(value); break;
        case 8: destination[index] = static_cast<uint8_t>(value); break;
        case 9: destination[index] = static_cast<bool>(value); break;
    }
}

extern "C" __global__ __aicore__ void cast_generic(GM_ADDR source, GM_ADDR destination, GM_ADDR metadata,
    int64_t count, int32_t rank, int32_t inputType, int32_t outputType) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t cores = GetBlockNum();
    const int64_t core = GetBlockIdx();
    const int64_t span = ((count - 1) / (cores * 256) + 1) * 256;
    const int64_t begin = core * span;
    const int64_t end = begin + span < count ? begin + span : count;
    auto layout = reinterpret_cast<__gm__ int64_t *>(metadata);
    for (int64_t linear = begin; linear < end; ++linear) {
        int64_t inputOffset = linear;
        int64_t outputOffset = linear;
        if (rank) {
            int64_t remaining = linear;
            inputOffset = 0;
            outputOffset = 0;
            for (int32_t axis = 0; axis < rank; ++axis) {
                const int64_t size = layout[3 * axis];
                const int64_t coordinate = remaining % size;
                remaining /= size;
                inputOffset += coordinate * layout[3 * axis + 1];
                outputOffset += coordinate * layout[3 * axis + 2];
            }
        }
        switch (inputType) {
            case 0: StoreValue(destination, outputOffset, outputType, reinterpret_cast<__gm__ float *>(source)[inputOffset]); break;
            case 1: {
                const bfloat16_t value = reinterpret_cast<__gm__ bfloat16_t *>(source)[inputOffset];
                StoreValue(destination, outputOffset, outputType, ToFloat<bfloat16_t>(value));
                break;
            }
            case 2: StoreValue(destination, outputOffset, outputType, static_cast<float>(reinterpret_cast<__gm__ half *>(source)[inputOffset])); break;
            case 4: StoreValue(destination, outputOffset, outputType, reinterpret_cast<__gm__ int64_t *>(source)[inputOffset]); break;
            case 5: StoreValue(destination, outputOffset, outputType, reinterpret_cast<__gm__ int32_t *>(source)[inputOffset]); break;
            case 6: StoreValue(destination, outputOffset, outputType, static_cast<int32_t>(reinterpret_cast<__gm__ int16_t *>(source)[inputOffset])); break;
            case 7: StoreValue(destination, outputOffset, outputType, static_cast<int32_t>(reinterpret_cast<__gm__ int8_t *>(source)[inputOffset])); break;
            case 8: StoreValue(destination, outputOffset, outputType, static_cast<int32_t>(source[inputOffset])); break;
            case 9: StoreValue(destination, outputOffset, outputType, static_cast<int32_t>(source[inputOffset] != 0)); break;
        }
    }
    // Write back scalar stores. DMA-only paths do not need a cache clean.
    GlobalTensor<uint8_t> written;
    written.SetGlobalBuffer(destination);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(written);
}
