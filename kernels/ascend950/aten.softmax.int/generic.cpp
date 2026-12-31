#include "kernel_operator.h"
#include "types.h"

using namespace AscendC;

constexpr int32_t chunkSize = 2048;

__aicore__ inline float ReadValue(GM_ADDR source, int64_t index, int32_t type)
{
    switch (type) {
        case SoftFloat: return reinterpret_cast<__gm__ float*>(source)[index];
        case SoftHalf: return static_cast<float>(reinterpret_cast<__gm__ half*>(source)[index]);
        case SoftBfloat: {
            bfloat16_t value = reinterpret_cast<__gm__ bfloat16_t*>(source)[index];
            return ToFloat(value);
        }
        case SoftByte:
        case SoftBool: return reinterpret_cast<__gm__ uint8_t*>(source)[index];
        case SoftChar: return reinterpret_cast<__gm__ int8_t*>(source)[index];
        case SoftShort: return reinterpret_cast<__gm__ int16_t*>(source)[index];
        case SoftInt: return reinterpret_cast<__gm__ int32_t*>(source)[index];
        case SoftLong: return reinterpret_cast<__gm__ int64_t*>(source)[index];
        case SoftU16: return reinterpret_cast<__gm__ uint16_t*>(source)[index];
        case SoftU32: return reinterpret_cast<__gm__ uint32_t*>(source)[index];
        case SoftU64: return reinterpret_cast<__gm__ uint64_t*>(source)[index];
        case SoftComplexHalf: return static_cast<float>(reinterpret_cast<__gm__ half*>(source)[2 * index]);
        case SoftComplexFloat: return reinterpret_cast<__gm__ float*>(source)[2 * index];
        default: return 0.0f;
    }
}

template <HardEvent event>
__aicore__ inline void SyncGeneric()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

__aicore__ inline void FloatRow(GM_ADDR source, GM_ADDR destination, int64_t width,
                                int64_t inputStride, int64_t outputStride, int64_t inputBase,
                                int64_t outputBase, int32_t sourceType, int32_t targetType)
{
    LocalTensor<float> values(TPosition::VECCALC, 0, chunkSize);
    LocalTensor<float> scratch(TPosition::VECCALC, 8192, chunkSize);
    LocalTensor<float> reduced(TPosition::VECCALC, 16384, 8);
    LocalTensor<half> narrow(TPosition::VECCALC, 16416, chunkSize);
    auto bf16 = narrow.ReinterpretCast<bfloat16_t>();
    LocalTensor<uint64_t> wide(TPosition::VECCALC, 20512, chunkSize);
    const bool wideInput = sourceType == SoftDouble || sourceType == SoftComplexDouble;
    float maximum = -__builtin_inff();
    float sum = 0.0f;
    for (int32_t pass = 0; pass < 3; ++pass) {
        for (int64_t start = 0; start < width;) {
            int32_t count = width - start < chunkSize ? width - start : chunkSize;
            if (wideInput) {
                int64_t step = sourceType == SoftComplexDouble ? 2 : 1;
                auto raw = reinterpret_cast<__gm__ uint64_t*>(source);
                for (int32_t column = 0; column < count; ++column) {
                    int64_t index = inputBase + (start + column) * inputStride;
                    wide.SetValue(column, raw[index * step]);
                }
                SyncGeneric<HardEvent::S_V>();
                Cast(values, wide.ReinterpretCast<double>(), RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
            } else {
                for (int32_t column = 0; column < count; ++column) {
                    int64_t index = inputBase + (start + column) * inputStride;
                    values.SetValue(column, ReadValue(source, index, sourceType));
                }
                SyncGeneric<HardEvent::S_V>();
            }
            if (targetType == SoftHalf) {
                Cast(narrow, values, RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
                Cast(values, narrow, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
            } else if (targetType == SoftBfloat) {
                Cast(bf16, values, RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
                Cast(values, bf16, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
            }
            if (pass == 0) {
                ReduceMax(reduced, values, scratch, count, false);
                SyncGeneric<HardEvent::V_S>();
                float partial = reduced.GetValue(0);
                maximum = partial > maximum ? partial : maximum;
            } else {
                Adds(values, values, -maximum, count);
                PipeBarrier<PIPE_V>();
                Exp(values, values, count);
                PipeBarrier<PIPE_V>();
                if (pass == 1) {
                    ReduceSum(reduced, values, scratch, count);
                    SyncGeneric<HardEvent::V_S>();
                    sum += reduced.GetValue(0);
                } else {
                    Muls(values, values, 1.0f / sum, count);
                    PipeBarrier<PIPE_V>();
                    if (targetType == SoftHalf) {
                        Cast(narrow, values, RoundMode::CAST_RINT, count);
                    } else if (targetType == SoftBfloat) {
                        Cast(bf16, values, RoundMode::CAST_RINT, count);
                    }
                    SyncGeneric<HardEvent::V_S>();
                    for (int32_t column = 0; column < count; ++column) {
                        int64_t index = outputBase + (start + column) * outputStride;
                        if (targetType == SoftFloat) {
                            reinterpret_cast<__gm__ float*>(destination)[index] = values.GetValue(column);
                        } else {
                            reinterpret_cast<__gm__ uint16_t*>(destination)[index] =
                                narrow.ReinterpretCast<uint16_t>().GetValue(column);
                        }
                    }
                }
            }
            start += count;
        }
    }
}

extern "C" __global__ __aicore__ void softmax_generic(
    GM_ADDR source, GM_ADDR destination, GM_ADDR metadata, int64_t rows, int64_t width,
    int64_t inner, int64_t axisStride, int32_t sourceType, int32_t targetType, int32_t axes,
    int64_t size0, int64_t stride0, int64_t size1, int64_t stride1, int64_t size2, int64_t stride2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t sizes[3] = {size0, size1, size2};
    const int64_t strides[3] = {stride0, stride1, stride2};
    auto layout = reinterpret_cast<__gm__ int64_t*>(metadata);
    for (int64_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        int64_t ordinal = row;
        int64_t inputBase = 0;
        for (int32_t axis = 0; axis < axes; ++axis) {
            int64_t extent = axes > 3 ? layout[2 * axis] : sizes[axis];
            int64_t stride = axes > 3 ? layout[2 * axis + 1] : strides[axis];
            inputBase += (ordinal % extent) * stride;
            ordinal /= extent;
        }
        int64_t outputBase = (row / inner) * width * inner + row % inner;
        FloatRow(source, destination, width, axisStride, inner, inputBase, outputBase,
                 sourceType, targetType);
    }
}
