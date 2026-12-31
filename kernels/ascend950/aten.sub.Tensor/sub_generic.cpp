#include "kernel_operator.h"
#include "sub_types.h"

using namespace AscendC;

template <typename Value>
__aicore__ inline Value ReadNumber(GM_ADDR address, int64_t offset, int32_t type) {
    switch (type) {
        case U8: return reinterpret_cast<__gm__ uint8_t*>(address)[offset];
        case I8: return reinterpret_cast<__gm__ int8_t*>(address)[offset];
        case I16: return reinterpret_cast<__gm__ int16_t*>(address)[offset];
        case I32: return reinterpret_cast<__gm__ int32_t*>(address)[offset];
        case I64: return reinterpret_cast<__gm__ int64_t*>(address)[offset];
        case F16: return static_cast<float>(reinterpret_cast<__gm__ half*>(address)[offset]);
        case BF16: {
            bfloat16_t value = reinterpret_cast<__gm__ bfloat16_t*>(address)[offset];
            return AscendC::Cast(value);
        }
        default: return reinterpret_cast<__gm__ float*>(address)[offset];
    }
}

__aicore__ inline void WriteInteger(GM_ADDR address, int64_t index, int32_t type, uint64_t value) {
    switch (type) {
        case U8:
        case I8: reinterpret_cast<__gm__ uint8_t*>(address)[index] = static_cast<uint8_t>(value); break;
        case I16: reinterpret_cast<__gm__ uint16_t*>(address)[index] = static_cast<uint16_t>(value); break;
        case I32: reinterpret_cast<__gm__ uint32_t*>(address)[index] = static_cast<uint32_t>(value); break;
        default: reinterpret_cast<__gm__ uint64_t*>(address)[index] = value; break;
    }
}

extern "C" __global__ __aicore__ void sub_generic(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output,
                                                  GM_ADDR metadata, int64_t numel, int32_t rank,
                                                  int32_t leftType, int32_t rightType, int32_t outType,
                                                  float negativeAlpha, int64_t integerAlpha) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto dims = reinterpret_cast<__gm__ int64_t*>(metadata);
    int64_t chunks = (numel + 255) / 256;
    int64_t begin = (chunks * GetBlockIdx() / GetBlockNum()) * 256;
    int64_t end = (chunks * (GetBlockIdx() + 1) / GetBlockNum()) * 256;
    if (end > numel) end = numel;
    for (int64_t index = begin; index < end; ++index) {
        int64_t remaining = index;
        int64_t leftOffset = 0;
        int64_t rightOffset = 0;
        for (int32_t axis = 0; axis < rank; ++axis) {
            int64_t extent = dims[axis * 3];
            int64_t coordinate = remaining % extent;
            remaining /= extent;
            leftOffset += coordinate * dims[axis * 3 + 1];
            rightOffset += coordinate * dims[axis * 3 + 2];
        }
        if (outType <= I64) {
            uint64_t left = ReadNumber<int64_t>(lhs, leftOffset, leftType);
            uint64_t right = ReadNumber<int64_t>(rhs, rightOffset, rightType);
            WriteInteger(output, index, outType, left - static_cast<uint64_t>(integerAlpha) * right);
        } else {
            float left = ReadNumber<float>(lhs, leftOffset, leftType);
            float right = ReadNumber<float>(rhs, rightOffset, rightType);
            float value = left + negativeAlpha * right;
            if (outType == F32) reinterpret_cast<__gm__ float*>(output)[index] = value;
            else if (outType == F16) reinterpret_cast<__gm__ half*>(output)[index] = static_cast<half>(value);
            else reinterpret_cast<__gm__ bfloat16_t*>(output)[index] = AscendC::Cast(value);
        }
    }
}
