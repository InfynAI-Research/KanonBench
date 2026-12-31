#include "kernel_operator.h"
#include "lib/math/sin.h"
#include "lib/math/cos.h"
#include "exp_types.h"

using namespace AscendC;

namespace {
constexpr int32_t kChunk = 1024;

struct ExpLayout {
    __gm__ int64_t* metadata;
    int32_t rank;
    int64_t sizes[3];
    int64_t strides[3];

    __aicore__ inline int64_t Offset(int64_t index) const {
        if (rank == 1) return index * strides[0];
        int64_t offset = 0;
        for (int32_t axis = 0; axis < rank; ++axis) {
            const int64_t size = axis < 3 ? sizes[axis] : metadata[2 * axis];
            const int64_t stride = axis < 3 ? strides[axis] : metadata[2 * axis + 1];
            offset += (index % size) * stride;
            index /= size;
        }
        return offset;
    }
};

template<class Value>
__aicore__ inline Value Read(GM_ADDR input, int64_t offset, int32_t type) {
    switch (type) {
        case ExpHalf: return static_cast<Value>(reinterpret_cast<__gm__ half*>(input)[offset]);
        case ExpBFloat: {
            const bfloat16_t value = reinterpret_cast<__gm__ bfloat16_t*>(input)[offset];
            return static_cast<Value>(ToFloat(value));
        }
        case ExpBool:
        case ExpByte: return static_cast<Value>(static_cast<int32_t>(input[offset]));
        case ExpChar: return static_cast<Value>(reinterpret_cast<__gm__ int8_t*>(input)[offset]);
        case ExpShort: return static_cast<Value>(reinterpret_cast<__gm__ int16_t*>(input)[offset]);
        case ExpInt: return static_cast<Value>(reinterpret_cast<__gm__ int32_t*>(input)[offset]);
        case ExpLong: return static_cast<Value>(reinterpret_cast<__gm__ int64_t*>(input)[offset]);
        case ExpUInt16: return static_cast<Value>(static_cast<int32_t>(reinterpret_cast<__gm__ uint16_t*>(input)[offset]));
        case ExpUInt32: return static_cast<Value>(static_cast<int64_t>(reinterpret_cast<__gm__ uint32_t*>(input)[offset]));
        case ExpUInt64: {
            const uint64_t value = reinterpret_cast<__gm__ uint64_t*>(input)[offset];
            if (value <= 0x7fffffffffffffffULL) return static_cast<Value>(static_cast<int64_t>(value));
            return static_cast<Value>(static_cast<int64_t>((value >> 1) | (value & 1))) * 2.0f;
        }
        default: return static_cast<Value>(reinterpret_cast<__gm__ float*>(input)[offset]);
    }
}

template<class Storage>
__aicore__ inline void ComplexExp(GM_ADDR input, GM_ADDR output, const ExpLayout& layout,
                                  int64_t start, int64_t end, int32_t flags) {
    auto source = reinterpret_cast<__gm__ Storage*>(input);
    auto result = reinterpret_cast<__gm__ Storage*>(output);
    constexpr uint32_t capacity = 256;
    constexpr uint32_t bytes = capacity * sizeof(float);
    LocalTensor<float> real(TPosition::VECIN, 0, capacity);
    LocalTensor<float> imag(TPosition::VECIN, bytes, capacity);
    LocalTensor<float> magnitude(TPosition::VECCALC, 2 * bytes, capacity);
    LocalTensor<float> cosine(TPosition::VECCALC, 3 * bytes, capacity);
    LocalTensor<float> sine(TPosition::VECCALC, 4 * bytes, capacity);
    LocalTensor<uint8_t> scratch(TPosition::VECCALC, 5 * bytes, 32768);
    for (int64_t base = start; base < end; base += capacity) {
        const uint32_t valid = end - base < capacity ? end - base : capacity;
        for (uint32_t lane = 0; lane < valid; ++lane) {
            const int64_t offset = layout.Offset(base + lane) * 2;
            const float realValue = static_cast<float>(source[offset]);
            const float imagValue = static_cast<float>(source[offset + 1]);
            real.SetValue(lane, flags & 1 ? -realValue : realValue);
            imag.SetValue(lane, flags == 1 || flags == 2 ? -imagValue : imagValue);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Exp(magnitude, real, static_cast<int32_t>(valid));
        Cos<float, false>(cosine, imag, scratch, valid);
        PipeBarrier<PIPE_V>();
        Sin<float, false>(sine, imag, scratch, valid);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t lane = 0; lane < valid; ++lane) {
            const float angle = imag.GetValue(lane);
            const float scale = magnitude.GetValue(lane);
            float realOut = scale;
            float imagOut = angle;
            if (angle != 0.0f) {
                if (!__builtin_isfinite(angle)) {
                    const float realValue = real.GetValue(lane);
                    realOut = __builtin_isinf(realValue) ? scale : __builtin_nanf("");
                    imagOut = realValue == -__builtin_huge_valf() ? 0.0f : __builtin_nanf("");
                } else {
                    realOut = scale * cosine.GetValue(lane);
                    imagOut = scale * sine.GetValue(lane);
                }
            }
            result[2 * (base + lane)] = static_cast<Storage>(realOut);
            result[2 * (base + lane) + 1] = static_cast<Storage>(imagOut);
        }
    }
}

template<class Storage>
__aicore__ inline void WriteTile(GM_ADDR output, int64_t start, LocalTensor<Storage> values, int32_t valid) {
    GlobalTensor<Storage> destination;
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ Storage*>(output) + start, valid);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint32_t bytes = valid * sizeof(Storage);
    if ((bytes & 31) == 0) {
        DataCopy(destination, values, valid);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(destination, values, params);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

__aicore__ inline void GatherExp(GM_ADDR input, GM_ADDR output, const ExpLayout& layout,
                                 int64_t start, int64_t end, int32_t sourceType, int32_t targetType, int32_t flags) {
    LocalTensor<float> source(TPosition::VECIN, 0, kChunk);
    LocalTensor<float> result(TPosition::VECOUT, kChunk * sizeof(float), kChunk);
    for (int64_t base = start; base < end; base += kChunk) {
        const int32_t valid = end - base < kChunk ? end - base : kChunk;
        if (sourceType == ExpFloat && layout.rank == 1 && flags == 0) {
            const int64_t stride = layout.strides[0];
            auto data = reinterpret_cast<__gm__ float*>(input) + base * stride;
            for (int32_t lane = 0; lane < valid; ++lane) source.SetValue(lane, data[lane * stride]);
        } else {
            for (int32_t lane = 0; lane < valid; ++lane) {
                const float value = Read<float>(input, layout.Offset(base + lane), sourceType);
                source.SetValue(lane, flags & 1 ? -value : value);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Exp(result, source, valid);
        if (targetType == ExpHalf) {
            auto packed = source.ReinterpretCast<half>();
            PipeBarrier<PIPE_V>();
            Cast(packed, result, RoundMode::CAST_RINT, valid);
            WriteTile(output, base, packed, valid);
        } else if (targetType == ExpBFloat) {
            auto packed = source.ReinterpretCast<bfloat16_t>();
            PipeBarrier<PIPE_V>();
            Cast(packed, result, RoundMode::CAST_RINT, valid);
            WriteTile(output, base, packed, valid);
        } else {
            WriteTile(output, base, result, valid);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
}
}

extern "C" __global__ __aicore__ void exp_general(GM_ADDR input, GM_ADDR output, GM_ADDR metadata,
    int64_t count, int32_t sourceType, int32_t targetType, int32_t flags, int32_t rank,
    int64_t size0, int64_t stride0, int64_t size1, int64_t stride1, int64_t size2, int64_t stride2) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const ExpLayout layout{reinterpret_cast<__gm__ int64_t*>(metadata), rank,
                        {size0, size1, size2}, {stride0, stride1, stride2}};
    const int64_t units = (count - 1) / 64 + 1;
    const int64_t blocks = GetBlockNum();
    const int64_t block = GetBlockIdx();
    const int64_t quotient = units / blocks;
    const int64_t remainder = units % blocks;
    const int64_t start = (block * quotient + (block < remainder ? block : remainder)) * 64;
    const int64_t end = block + 1 == blocks ? count : start + (quotient + (block < remainder)) * 64;
    if (targetType == ExpComplexFloat) {
        ComplexExp<float>(input, output, layout, start, end, flags);
    } else if (targetType == ExpComplexHalf) {
        ComplexExp<half>(input, output, layout, start, end, flags);
    } else {
        GatherExp(input, output, layout, start, end, sourceType, targetType, flags);
    }
}
