#include "kernel_operator.h"
#include "types.h"

using namespace AscendC;

namespace {
__aicore__ inline int64_t readInteger(GM_ADDR data, int64_t index, int32_t type, int64_t constant) {
    switch (type) {
        case U8: return ((__gm__ uint8_t *)data)[index];
        case I8: return ((__gm__ int8_t *)data)[index];
        case I16: return ((__gm__ int16_t *)data)[index];
        case I32: return ((__gm__ int32_t *)data)[index];
        case I64: return ((__gm__ int64_t *)data)[index];
        case BOOL: return ((__gm__ uint8_t *)data)[index] != 0;
        default: return constant;
    }
}

__aicore__ inline float readFloat(GM_ADDR data, int64_t index, int32_t type, float constant) {
    switch (type) {
        case F16: {
            half value = ((__gm__ half *)data)[index];
            return static_cast<float>(value);
        }
        case BF16: {
            bfloat16_t value = ((__gm__ bfloat16_t *)data)[index];
            return ToFloat(value);
        }
        case F32: return ((__gm__ float *)data)[index];
        case SCALAR: return constant;
        default: return static_cast<float>(readInteger(data, index, type, 0));
    }
}

__aicore__ inline void writeInteger(GM_ADDR data, int64_t index, int32_t type, uint64_t value) {
    switch (type) {
        case BOOL: ((__gm__ uint8_t *)data)[index] = value != 0; break;
        case U8: case I8: ((__gm__ uint8_t *)data)[index] = value; break;
        case I16: ((__gm__ uint16_t *)data)[index] = value; break;
        case I32: ((__gm__ uint32_t *)data)[index] = value; break;
        default: ((__gm__ uint64_t *)data)[index] = value; break;
    }
}

class FloatRun {
    TQue<QuePosition::VECIN, 1> leftQueue, rightQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    GlobalTensor<float> left, right, output;
public:
    __aicore__ inline void init(TPipe &pipe, GM_ADDR first, GM_ADDR second, GM_ADDR dest) {
        left.SetGlobalBuffer((__gm__ float *)first);
        right.SetGlobalBuffer((__gm__ float *)second);
        output.SetGlobalBuffer((__gm__ float *)dest);
        pipe.InitBuffer(leftQueue, 1, 4096 * sizeof(float));
        pipe.InitBuffer(rightQueue, 1, 4096 * sizeof(float));
        pipe.InitBuffer(outputQueue, 1, 4096 * sizeof(float));
    }
    __aicore__ inline void add(int64_t first, int64_t second, int64_t dest, uint32_t length, float factor) {
        auto lhs = leftQueue.AllocTensor<float>();
        auto rhs = rightQueue.AllocTensor<float>();
        DataCopyExtParams params{1, length * 4, 0, 0, 0};
        DataCopyPadExtParams<float> padding{false, 0, 0, 0};
        DataCopyPad(lhs, left[first], params, padding);
        DataCopyPad(rhs, right[second], params, padding);
        leftQueue.EnQue(lhs);
        rightQueue.EnQue(rhs);
        auto leftReady = leftQueue.DeQue<float>();
        auto rightReady = rightQueue.DeQue<float>();
        auto result = outputQueue.AllocTensor<float>();
        Muls(result, rightReady, factor, length);
        PipeBarrier<PIPE_V>();
        Add(result, leftReady, result, length);
        outputQueue.EnQue(result);
        leftQueue.FreeTensor(leftReady);
        rightQueue.FreeTensor(rightReady);
        auto ready = outputQueue.DeQue<float>();
        DataCopyPad(output[dest], ready, params);
        outputQueue.FreeTensor(ready);
    }
};
}

extern "C" __global__ __aicore__ void strided_add(GM_ADDR first, GM_ADDR second, GM_ADDR dest,
    GM_ADDR metadata, int64_t count, int32_t dims, int64_t inner, int64_t leftStep, int64_t rightStep,
    int32_t leftType, int32_t rightType, int32_t outType, float factor, float constant,
    int64_t intFactor, int64_t intConstant) {
    auto meta = (__gm__ int64_t *)metadata;
    int64_t units = (count + 63) / 64;
    int64_t begin = units * GetBlockIdx() / GetBlockNum() * 64;
    int64_t end = units * (GetBlockIdx() + 1) / GetBlockNum() * 64;
    if (end > count) end = count;
    bool vectorRun = leftType == F32 && rightType == F32 && outType == F32 &&
                     leftStep == 1 && rightStep == 1 && inner >= 64;
    TPipe pipe;
    FloatRun vector;
    if (vectorRun) vector.init(pipe, first, second, dest);
    while (begin < end) {
        int64_t coordinate = begin % inner;
        int64_t outer = begin / inner;
        int64_t leftOffset = coordinate * leftStep, rightOffset = coordinate * rightStep;
        for (int32_t axis = 1; axis < dims; ++axis) {
            int64_t extent = meta[axis * 3];
            int64_t index = outer % extent;
            leftOffset += index * meta[axis * 3 + 1];
            rightOffset += index * meta[axis * 3 + 2];
            outer /= extent;
        }
        int64_t length = inner - coordinate;
        if (length > end - begin) length = end - begin;
        if (length > 4096) length = 4096;
        if (vectorRun) {
            vector.add(leftOffset, rightOffset, begin, length, factor);
        } else {
            for (int64_t index = 0; index < length; ++index) {
                int64_t destIndex = begin + index;
                if (outType == F32 || outType == F16 || outType == BF16) {
                    float lhs = readFloat(first, leftOffset, leftType, 0.0f);
                    float rhs = readFloat(second, rightOffset, rightType, constant);
                    float result = lhs + factor * rhs;
                    if (outType == F32) ((__gm__ float *)dest)[destIndex] = result;
                    else if (outType == F16) ((__gm__ half *)dest)[destIndex] = (half)result;
                    else ((__gm__ bfloat16_t *)dest)[destIndex] = ToBfloat16(result);
                } else {
                    uint64_t lhs = readInteger(first, leftOffset, leftType, 0);
                    uint64_t rhs = readInteger(second, rightOffset, rightType, intConstant);
                    uint64_t result = outType == BOOL ? (lhs || (intFactor && rhs)) : lhs + (uint64_t)intFactor * rhs;
                    writeInteger(dest, destIndex, outType, result);
                }
                leftOffset += leftStep;
                rightOffset += rightStep;
            }
        }
        begin += length;
    }
}
