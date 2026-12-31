#include "kernel_operator.h"

using namespace AscendC;

namespace {
enum ScalarKind : int64_t {
    Byte = 0, Char = 1, Short = 2, Int = 3, Long = 4, Half = 5, Float = 6, Double = 7,
    ComplexHalf = 8, ComplexFloat = 9, ComplexDouble = 10, Bool = 11, BFloat = 15,
    UInt16 = 27, UInt32 = 28, UInt64 = 29
};

__aicore__ inline int64_t ReadInteger(GM_ADDR source, int64_t kind, uint32_t index) {
    switch (kind) {
        case Bool: return source[index] != 0;
        case Byte: return source[index];
        case Char: return reinterpret_cast<__gm__ int8_t *>(source)[index];
        case Short: return reinterpret_cast<__gm__ int16_t *>(source)[index];
        case Int: return reinterpret_cast<__gm__ int32_t *>(source)[index];
        case UInt16: return reinterpret_cast<__gm__ uint16_t *>(source)[index];
        case UInt32: return reinterpret_cast<__gm__ uint32_t *>(source)[index];
        default: return reinterpret_cast<__gm__ int64_t *>(source)[index];
    }
}

__aicore__ inline void Convert(GM_ADDR source, LocalTensor<uint8_t> &buffer,
                               LocalTensor<uint8_t> &scratch, int64_t srcKind,
                               int64_t dstKind, uint32_t count) {
    const bool srcComplex = srcKind >= ComplexHalf && srcKind <= ComplexDouble;
    const bool dstComplex = dstKind >= ComplexHalf && dstKind <= ComplexDouble;
    const uint32_t components = dstComplex ? count * 2 : count;
    if (dstKind <= Long || dstKind == Bool || dstKind >= UInt16) {
        for (uint32_t index = 0; index < count; ++index) {
            const int64_t value = ReadInteger(source, srcKind, index);
            switch (dstKind) {
                case Byte: case Char: case Bool: buffer.SetValue(index, static_cast<uint8_t>(value)); break;
                case Short: case UInt16: buffer.ReinterpretCast<int16_t>().SetValue(index, value); break;
                case Int: case UInt32: buffer.ReinterpretCast<int32_t>().SetValue(index, value); break;
                default: buffer.ReinterpretCast<int64_t>().SetValue(index, value); break;
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        return;
    }
    if (srcKind == Double && dstKind == ComplexDouble) {
        auto values = buffer.ReinterpretCast<int64_t>();
        for (uint32_t index = 0; index < count; ++index) {
            values.SetValue(index * 2, reinterpret_cast<__gm__ int64_t *>(source)[index]);
            values.SetValue(index * 2 + 1, 0);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        return;
    }
    auto floats = scratch[65536].ReinterpretCast<float>();
    auto integers = scratch.ReinterpretCast<int64_t>();
    const bool integerSource = srcKind <= Long || srcKind == Bool || srcKind >= UInt16;
    for (uint32_t index = 0; index < components; ++index) {
        const bool imaginaryZero = dstComplex && !srcComplex && (index & 1);
        const uint32_t inputIndex = dstComplex && !srcComplex ? index / 2 : index;
        if (integerSource) {
            integers.SetValue(index, imaginaryZero ? 0 : ReadInteger(source, srcKind, inputIndex));
        } else if (srcKind == Half || srcKind == ComplexHalf || srcKind == BFloat) {
            scratch.ReinterpretCast<uint16_t>().SetValue(index, imaginaryZero ? 0 :
                reinterpret_cast<__gm__ uint16_t *>(source)[inputIndex]);
        } else {
            floats.SetValue(index, imaginaryZero ? 0.0f : reinterpret_cast<__gm__ float *>(source)[inputIndex]);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    if (integerSource) {
        Cast(floats, integers, RoundMode::CAST_RINT, components);
    } else if (srcKind == BFloat) {
        Cast(floats, scratch.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, components);
    } else if (srcKind == Half || srcKind == ComplexHalf) {
        Cast(floats, scratch.ReinterpretCast<half>(), RoundMode::CAST_NONE, components);
    }
    PipeBarrier<PIPE_V>();
    if (dstKind == Half || dstKind == ComplexHalf) {
        Cast(buffer.ReinterpretCast<half>(), floats, RoundMode::CAST_RINT, components);
    } else if (dstKind == BFloat) {
        Cast(buffer.ReinterpretCast<bfloat16_t>(), floats, RoundMode::CAST_RINT, components);
    } else {
        Adds(buffer.ReinterpretCast<float>(), floats, 0.0f, components);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}

__aicore__ inline void Generic(GM_ADDR source, GM_ADDR destination, __gm__ int64_t *metadata,
                               int64_t jobs, int64_t tiles, int64_t capacity) {
    const int64_t rank = metadata[0];
    const int64_t run = metadata[1];
    const int64_t base = metadata[2];
    const int64_t srcKind = metadata[3];
    const int64_t dstKind = metadata[4];
    const int64_t srcSize = metadata[5];
    const int64_t dstSize = metadata[6];
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 114688);
    auto buffer = storage.Get<uint8_t>();
    auto scratch = buffer[16384];
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(source);
    output.SetGlobalBuffer(destination);
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    for (int64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
        int64_t outer = job / tiles;
        const int64_t inner = (job - outer * tiles) * capacity;
        int64_t srcOffset = inner;
        int64_t dstOffset = base + inner;
        for (int64_t axis = 0; axis < rank; ++axis) {
            const int64_t extent = metadata[7 + axis * 3];
            const int64_t coordinate = outer % extent;
            outer /= extent;
            srcOffset += coordinate * metadata[8 + axis * 3];
            dstOffset += coordinate * metadata[9 + axis * 3];
        }
        const uint32_t count = run - inner < capacity ? run - inner : capacity;
        const uint32_t bytes = count * dstSize;
        DataCopyExtParams transfer{1, bytes, 0, 0, 0};
        if (srcKind == dstKind) {
            DataCopyPad(buffer, input[srcOffset * srcSize], transfer, pad);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        } else {
            Convert(source + srcOffset * srcSize, buffer, scratch, srcKind, dstKind, count);
        }
        DataCopyPad(output[dstOffset * dstSize], buffer, transfer);
        if (srcKind == dstKind) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
}
}

extern "C" __global__ __aicore__ void cat_generic(GM_ADDR source, GM_ADDR destination,
    GM_ADDR descriptors, int64_t offset, int64_t jobs, int64_t tiles, int64_t capacity) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Generic(source, destination, reinterpret_cast<__gm__ int64_t *>(descriptors) + offset, jobs, tiles, capacity);
}
