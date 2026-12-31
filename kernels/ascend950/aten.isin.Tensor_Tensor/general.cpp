#include "kernel_operator.h"
#include "types.h"

using namespace AscendC;

constexpr uint32_t OutputTile = 128;
constexpr uint32_t TestTile = 512;

__aicore__ inline int64_t logicalOffset(int64_t index, __gm__ const int64_t *layout, int32_t rank) {
    if (!rank) return index;
    int64_t offset = 0;
    for (int32_t axis = 0; axis < rank; ++axis) {
        const int64_t size = layout[2 * axis];
        offset += (index % size) * layout[2 * axis + 1];
        index /= size;
    }
    return offset;
}

__aicore__ inline uint32_t typeBytes(int32_t type) {
    if (type == IsinI64 || type == IsinF64) return 8;
    if (type == IsinI32 || type == IsinF32) return 4;
    return type <= IsinI8 ? 1 : 2;
}

template<class Value>
__aicore__ inline Value readGlobal(GM_ADDR input, int64_t index, int32_t type) {
    switch (type) {
        case IsinU8: return input[index];
        case IsinI8: return reinterpret_cast<__gm__ int8_t *>(input)[index];
        case IsinI16: return reinterpret_cast<__gm__ int16_t *>(input)[index];
        case IsinI32: return reinterpret_cast<__gm__ int32_t *>(input)[index];
        case IsinI64: return reinterpret_cast<__gm__ int64_t *>(input)[index];
        case IsinF16: return static_cast<float>(reinterpret_cast<__gm__ half *>(input)[index]);
        case IsinBF16: {
            const bfloat16_t value = reinterpret_cast<__gm__ bfloat16_t *>(input)[index];
            return AscendC::Cast(value);
        }
        case IsinF32: return reinterpret_cast<__gm__ float *>(input)[index];
        default: return reinterpret_cast<__gm__ int64_t *>(input)[index];
    }
}

template<class Value>
__aicore__ inline Value readLocal(LocalTensor<uint8_t> input, uint32_t index, int32_t type) {
    switch (type) {
        case IsinU8: return input.GetValue(index);
        case IsinI8: return input.ReinterpretCast<int8_t>().GetValue(index);
        case IsinI16: return input.ReinterpretCast<int16_t>().GetValue(index);
        case IsinI32: return input.ReinterpretCast<int32_t>().GetValue(index);
        case IsinI64: return input.ReinterpretCast<int64_t>().GetValue(index);
        case IsinF16: return static_cast<float>(input.ReinterpretCast<half>().GetValue(index));
        case IsinBF16: return AscendC::Cast(input.ReinterpretCast<bfloat16_t>().GetValue(index));
        case IsinF32: return input.ReinterpretCast<float>().GetValue(index);
        default: return input.ReinterpretCast<int64_t>().GetValue(index);
    }
}

template<class Value>
__aicore__ inline Value promote(Value value, int32_t common) {
    if (common == IsinF16) return static_cast<float>(static_cast<half>(static_cast<float>(value)));
    if (common == IsinBF16) return AscendC::Cast(AscendC::Cast(static_cast<float>(value)));
    return value;
}

class Membership {
public:
    GM_ADDR elements;
    GM_ADDR tests;
    __gm__ const int64_t *layout;
    int64_t count, testCount;
    int32_t elementType, testType, common, elementRank, testRank;
    uint32_t flip;
    GlobalTensor<uint8_t> result, testBytes;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TBuf<QuePosition::VECCALC> outputBuffer;
    TBuf<QuePosition::VECCALC> wideBuffer;

    __aicore__ inline bool wideEqual(int64_t elementOffset, int64_t testOffset) {
        const bool leftWide = elementType == IsinF64;
        GM_ADDR wideInput = leftWide ? elements : tests;
        GM_ADDR otherInput = leftWide ? tests : elements;
        const int64_t wideIndex = leftWide ? elementOffset : testOffset;
        const int64_t otherIndex = leftWide ? testOffset : elementOffset;
        const int32_t otherType = leftWide ? testType : elementType;
        auto storage = wideBuffer.Get<uint8_t>();
        auto wide = storage.ReinterpretCast<double>();
        auto other = storage[512].ReinterpretCast<double>();
        auto integer = storage[1024].ReinterpretCast<int64_t>();
        auto mask = storage[1536];
        wide.SetValue(0, reinterpret_cast<__gm__ double *>(wideInput)[wideIndex]);
        if (otherType == IsinF64) {
            other.SetValue(0, reinterpret_cast<__gm__ double *>(otherInput)[otherIndex]);
        } else if (otherType <= IsinI64) {
            integer.SetValue(0, readGlobal<int64_t>(otherInput, otherIndex, otherType));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        if (otherType > IsinI64 && otherType != IsinF64) {
            auto lower = storage[512].ReinterpretCast<float>();
            auto upper = storage[1024].ReinterpretCast<float>();
            Cast(lower, wide, RoundMode::CAST_FLOOR, 1);
            Cast(upper, wide, RoundMode::CAST_CEIL, 1);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float value = readGlobal<float>(otherInput, otherIndex, otherType);
            return lower.GetValue(0) == value && upper.GetValue(0) == value;
        }
        if (otherType <= IsinI64) {
            Cast(other, integer, RoundMode::CAST_RINT, 1);
            PipeBarrier<PIPE_V>();
        }
        Compares(mask, wide, other.GetValue(0), CMPMODE::EQ, 1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return (mask.GetValue(0) & 1) != 0;
    }

    __aicore__ inline void stage(int64_t start, uint32_t length) {
        auto local = inputQueue.AllocTensor<uint8_t>();
        const uint32_t width = typeBytes(testType);
        const uint32_t bytes = length * width;
        if (bytes % 32 == 0) {
            DataCopy(local, testBytes[start * width], bytes);
        } else {
            DataCopyExtParams copy{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
            DataCopyPad(local, testBytes[start * width], copy, pad);
        }
        inputQueue.EnQue(local);
    }

    template<class Value>
    __aicore__ inline void run() {
        const int64_t units = (count - 1) / 32 + 1;
        const int64_t begin = units * GetBlockIdx() / GetBlockNum() * 32;
        const int64_t limit = units * (GetBlockIdx() + 1) / GetBlockNum() * 32;
        const int64_t end = limit < count ? limit : count;
        const bool staged = common != IsinF64 && !testRank && testCount >= TestTile;
        if (common == IsinF64) pipe.InitBuffer(wideBuffer, 1600);
        if (staged) {
            pipe.InitBuffer(inputQueue, 2, TestTile * 8);
            testBytes.SetGlobalBuffer(tests, testCount * typeBytes(testType));
        }
        pipe.InitBuffer(outputBuffer, OutputTile);
        auto flags = outputBuffer.Get<uint8_t>();
        for (int64_t base = begin; base < end; base += OutputTile) {
            const uint32_t length = end - base < OutputTile ? end - base : OutputTile;
            for (uint32_t query = 0; query < length; ++query) flags.SetValue(query, 0);
            uint32_t remaining = length;
            if (staged) stage(0, TestTile);
            for (int64_t start = 0; start < testCount && remaining; start += TestTile) {
                const uint32_t valid = testCount - start < TestTile ? testCount - start : TestTile;
                LocalTensor<uint8_t> local;
                if (staged) {
                    local = inputQueue.DeQue<uint8_t>();
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                }
                for (uint32_t query = 0; query < length; ++query) {
                    if (flags.GetValue(query)) continue;
                    const int64_t offset = logicalOffset(base + query, layout, elementRank);
                    Value value = 0;
                    if (common != IsinF64) {
                        value = promote(readGlobal<Value>(elements, offset, elementType), common);
                    }
                    for (uint32_t index = 0; index < valid; ++index) {
                        const int64_t testOffset = logicalOffset(start + index, layout + 2 * elementRank, testRank);
                        bool matched;
                        if (common == IsinF64) {
                            matched = wideEqual(offset, testOffset);
                        } else {
                            const Value candidate = staged ? readLocal<Value>(local, index, testType) :
                                readGlobal<Value>(tests, testOffset, testType);
                            matched = value == promote(candidate, common);
                        }
                        if (matched) {
                            flags.SetValue(query, 1);
                            --remaining;
                            break;
                        }
                    }
                }
                if (staged) {
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    inputQueue.FreeTensor(local);
                    const int64_t next = start + TestTile;
                    if (remaining && next < testCount) {
                        stage(next, testCount - next < TestTile ? testCount - next : TestTile);
                    }
                }
            }
            if (flip) {
                for (uint32_t query = 0; query < length; ++query) {
                    flags.SetValue(query, flags.GetValue(query) ^ 1);
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            if (length % 32 == 0) {
                DataCopy(result[base], flags, length);
            } else {
                DataCopyExtParams copy{1, length, 0, 0, 0};
                DataCopyPad(result[base], flags, copy);
            }
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
};

extern "C" __global__ __aicore__ void isin_general(
    GM_ADDR elements, GM_ADDR tests, GM_ADDR output, GM_ADDR metadata,
    int64_t count, int64_t testCount, int32_t elementType, int32_t testType,
    int32_t common, int32_t elementRank, int32_t testRank, uint32_t flip) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Membership operation;
    operation.elements = elements;
    operation.tests = tests;
    operation.result.SetGlobalBuffer(output, count);
    operation.layout = reinterpret_cast<__gm__ const int64_t *>(metadata);
    operation.count = count;
    operation.testCount = testCount;
    operation.elementType = elementType;
    operation.testType = testType;
    operation.common = common;
    operation.elementRank = elementRank;
    operation.testRank = testRank;
    operation.flip = flip;
    if (common >= IsinF16 && common != IsinF64) operation.run<float>();
    else operation.run<int64_t>();
}
