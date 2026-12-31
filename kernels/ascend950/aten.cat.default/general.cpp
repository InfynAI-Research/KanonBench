#include "kernel_operator.h"
#include "simt_api/cpp/kernel_simt_intf.h"
#include "simt_api/cpp/kernel_simt_utils.h"
#include "types.h"

using namespace AscendC;

namespace {
__simt_callee__ inline void Store(__gm__ uint8_t *destination, int64_t type, float value) {
    switch (type) {
        case CatHalf: *reinterpret_cast<__gm__ half *>(destination) = static_cast<half>(value); break;
        case CatBFloat: *reinterpret_cast<__gm__ bfloat16_t *>(destination) = static_cast<bfloat16_t>(value); break;
        case CatFloat: *reinterpret_cast<__gm__ float *>(destination) = value; break;
    }
}

template <typename Value>
__simt_callee__ inline void Store(__gm__ uint8_t *destination, int64_t type, Value value) {
    switch (type) {
        case CatBool: *destination = value != 0; break;
        case CatByte: *destination = static_cast<uint8_t>(value); break;
        case CatChar: *reinterpret_cast<__gm__ int8_t *>(destination) = static_cast<int8_t>(value); break;
        case CatShort: *reinterpret_cast<__gm__ int16_t *>(destination) = static_cast<int16_t>(value); break;
        case CatInt: *reinterpret_cast<__gm__ int32_t *>(destination) = static_cast<int32_t>(value); break;
        case CatLong: *reinterpret_cast<__gm__ int64_t *>(destination) = static_cast<int64_t>(value); break;
        case CatUInt16: *reinterpret_cast<__gm__ uint16_t *>(destination) = static_cast<uint16_t>(value); break;
        case CatUInt32: *reinterpret_cast<__gm__ uint32_t *>(destination) = static_cast<uint32_t>(value); break;
        case CatUInt64: *reinterpret_cast<__gm__ uint64_t *>(destination) = static_cast<uint64_t>(value); break;
        case CatHalf: *reinterpret_cast<__gm__ half *>(destination) = static_cast<half>(value); break;
        case CatBFloat: *reinterpret_cast<__gm__ bfloat16_t *>(destination) = static_cast<bfloat16_t>(static_cast<float>(value)); break;
        case CatFloat: *reinterpret_cast<__gm__ float *>(destination) = static_cast<float>(value); break;
    }
}

__simt_callee__ inline void Convert(__gm__ uint8_t *source, __gm__ uint8_t *destination,
                               int64_t inputType, int64_t outputType) {
    switch (inputType) {
        case CatBool:
        case CatByte: Store(destination, outputType, *source); break;
        case CatChar: Store(destination, outputType, *reinterpret_cast<__gm__ int8_t *>(source)); break;
        case CatShort: Store(destination, outputType, *reinterpret_cast<__gm__ int16_t *>(source)); break;
        case CatInt: Store(destination, outputType, *reinterpret_cast<__gm__ int32_t *>(source)); break;
        case CatLong: Store(destination, outputType, *reinterpret_cast<__gm__ int64_t *>(source)); break;
        case CatUInt16: Store(destination, outputType, *reinterpret_cast<__gm__ uint16_t *>(source)); break;
        case CatUInt32: Store(destination, outputType, *reinterpret_cast<__gm__ uint32_t *>(source)); break;
        case CatUInt64: Store(destination, outputType, *reinterpret_cast<__gm__ uint64_t *>(source)); break;
        case CatHalf: Store(destination, outputType, static_cast<float>(*reinterpret_cast<__gm__ half *>(source))); break;
        case CatBFloat: Store(destination, outputType, static_cast<float>(*reinterpret_cast<__gm__ bfloat16_t *>(source))); break;
        case CatFloat: Store(destination, outputType, *reinterpret_cast<__gm__ float *>(source)); break;
        case CatDouble:
            *reinterpret_cast<__gm__ uint64_t *>(destination) = *reinterpret_cast<__gm__ uint64_t *>(source);
            break;
    }
}

__simt_callee__ inline int64_t Component(int64_t type) {
    if (type == CatComplexHalf) return CatHalf;
    if (type == CatComplexFloat) return CatFloat;
    if (type == CatComplexDouble) return CatDouble;
    return type;
}
}

__simt_vf__ void CatElements(
    GM_ADDR metadata, GM_ADDR destination, int64_t rank, int64_t axis, int64_t total,
    int64_t inner, int64_t outputType, int64_t outputBytes, uint32_t block, uint32_t blocks) {
    auto sizes = reinterpret_cast<__gm__ int64_t *>(metadata);
    auto outputStrides = sizes + rank;
    auto inputs = outputStrides + rank;
    const int64_t descriptor = rank + 4;
    const int64_t begin = block * 128 + Simt::GetThreadIdx<0>();
    for (int64_t index = begin; index < total; index += blocks * 128) {
        const int64_t axisIndex = index / inner % sizes[axis];
        auto input = inputs;
        int64_t prefix = 0;
        while (axisIndex >= input[0]) {
            prefix = input[0];
            input += descriptor;
        }
        int64_t remaining = index;
        int64_t sourceOffset = 0;
        int64_t outputOffset = 0;
        for (int64_t dim = rank - 1; dim >= 0; --dim) {
            const int64_t coordinate = remaining % sizes[dim];
            remaining /= sizes[dim];
            sourceOffset += (coordinate - (dim == axis ? prefix : 0)) * input[4 + dim];
            outputOffset += coordinate * outputStrides[dim];
        }
        auto source = reinterpret_cast<__gm__ uint8_t *>(input[1]) + sourceOffset * input[3];
        auto output = destination + outputOffset * outputBytes;
        const int64_t inputType = input[2];
        if (inputType == outputType) {
            for (int64_t byte = 0; byte < outputBytes; ++byte) output[byte] = source[byte];
        } else {
            const int64_t srcComponent = Component(inputType);
            const int64_t dstComponent = Component(outputType);
            Convert(source, output, srcComponent, dstComponent);
            if (dstComponent != outputType) {
                if (srcComponent != inputType) {
                    Convert(source + input[3] / 2, output + outputBytes / 2, srcComponent, dstComponent);
                } else {
                    Store(output + outputBytes / 2, dstComponent, 0);
                }
            }
        }
    }
}

extern "C" __global__ __aicore__ void cat_general(
    GM_ADDR metadata, GM_ADDR destination, int64_t rank, int64_t axis, int64_t total,
    int64_t inner, int64_t outputType, int64_t outputBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Simt::VF_CALL<CatElements>(Simt::Dim3(128), metadata, destination, rank, axis, total,
                               inner, outputType, outputBytes, GetBlockIdx(), GetBlockNum());
}
