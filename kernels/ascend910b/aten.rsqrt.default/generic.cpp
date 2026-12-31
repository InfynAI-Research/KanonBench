#include "kernel_operator.h"
using namespace AscendC;

enum Kind { Byte, Char, Short, Int, Long, Half, Float, Double, ComplexHalf, ComplexFloat,
            ComplexDouble, Bool, BF16 = 15, U16 = 27, U32, U64 };

struct InputLayout {
    int rank;
    uint64_t size0, stride0, size1, stride1;
    __gm__ uint64_t* meta;
    __aicore__ inline uint64_t offset(uint64_t index) const {
        if (!rank) return index;
        uint64_t pos = index % size0 * stride0;
        if (rank == 1) return pos;
        index /= size0;
        pos += index % size1 * stride1;
        if (rank == 2) return pos;
        index /= size1;
        for (int dim = 2; dim < rank; ++dim) {
            uint64_t extent = meta[2 * dim];
            pos += index % extent * meta[2 * dim + 1];
            index /= extent;
        }
        return pos;
    }
};

// Negate integral views in the source type, before the promotion to FP32.
// In particular integer zero stays positive zero and INT_MIN maps to itself.
template<class Signed>
__aicore__ inline float signedInput(Signed value, bool negative) {
    constexpr int64_t largest = static_cast<int64_t>((uint64_t(1) << (8 * sizeof(Signed) - 1)) - 1);
    const int64_t wide = static_cast<int64_t>(value);
    return static_cast<float>(negative && wide != -largest - 1 ? -wide : wide);
}

template<class Unsigned>
__aicore__ inline float unsignedInput(Unsigned value, bool negative) {
    if (negative) value = static_cast<Unsigned>(uint64_t(0) - static_cast<uint64_t>(value));
    const uint64_t wide = static_cast<uint64_t>(value);
    if (wide >> 63) {
        // The shift puts the positive integer in int64 range. Fold the discarded
        // bit into the low bit so a value just above halfway cannot become a tie.
        const uint64_t halfSticky = (wide >> 1) | (wide & uint64_t(1));
        return static_cast<float>(static_cast<int64_t>(halfSticky)) * 2.0f;
    }
    return static_cast<float>(static_cast<int64_t>(wide));
}

template<class Bits>
__aicore__ inline Bits realBits(Bits bits, bool negative) {
    // Preserve zeros, subnormals and NaN payloads when resolving a negative view.
    constexpr uint32_t sign = uint32_t(1) << (sizeof(Bits) * 8 - 1);
    return negative ? static_cast<Bits>(bits ^ sign) : bits;
}

__aicore__ inline float readInteger(GM_ADDR src, int kind, uint64_t pos, bool negative) {
    switch (kind) {
        case Bool: return signedInput(static_cast<int32_t>(src[pos] != 0), negative);
        case Char: return signedInput(((__gm__ int8_t*)src)[pos], negative);
        case Short: return signedInput(((__gm__ int16_t*)src)[pos], negative);
        case Int: return signedInput(((__gm__ int32_t*)src)[pos], negative);
        case Long: return signedInput(((__gm__ int64_t*)src)[pos], negative);
        case U16: return unsignedInput(((__gm__ uint16_t*)src)[pos], negative);
        case U32: return unsignedInput(((__gm__ uint32_t*)src)[pos], negative);
        case U64: return unsignedInput(((__gm__ uint64_t*)src)[pos], negative);
        default: return unsignedInput(static_cast<uint8_t>(src[pos]), negative);
    }
}

__aicore__ inline float singleRoot(float value) {
    LocalTensor<float> scratch(TPosition::VECCALC, 4608, 8);
    scratch.SetValue(0, value);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Sqrt(scratch, scratch, 1);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return scratch.GetValue(0);
}

template<class Real>
__aicore__ inline void complexValue(__gm__ Real* src, __gm__ Real* dst, int flags) {
    float real = src[0], imag = src[1];
    if (flags & 1) { real = -real; imag = -imag; }
    if (flags & 2) imag = -imag;
    float absReal = __builtin_fabsf(real), absImag = __builtin_fabsf(imag);
    float scale = absReal > absImag ? absReal : absImag;
    if (absReal == __builtin_inff() || absImag == __builtin_inff()) {
        dst[0] = 0; dst[1] = 0;
    } else if (real == 0 && imag == 0) {
        dst[0] = __builtin_inff(); dst[1] = __builtin_nanf("");
    } else {
        float horiz = absReal / scale, vert = absImag / scale;
        float radius = singleRoot(horiz * horiz + vert * vert);
        float major = singleRoot((radius + horiz) * 0.5f);
        float minor = vert / (2 * major);
        float factor = 1.0f / (singleRoot(scale) * radius);
        dst[0] = (real < 0 ? minor : major) * factor;
        float magnitude = (real < 0 ? major : minor) * factor;
        dst[1] = __builtin_signbit(imag) ? magnitude : -magnitude;
    }
}

extern "C" __global__ __aicore__ void generic_vec(GM_ADDR src, GM_ADDR dst, uint64_t total,
    int kind, int target, int flags, int rank, uint64_t size0, uint64_t stride0,
    uint64_t size1, uint64_t stride1, GM_ADDR extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    InitSocState();
    InputLayout layout{rank, size0, stride0, size1, stride1, (__gm__ uint64_t*)extra};
    constexpr uint32_t tile = 256;
    LocalTensor<float> values(TPosition::VECCALC, 0, tile);
    LocalTensor<float> roots(TPosition::VECCALC, 1024, tile);
    LocalTensor<float> ones(TPosition::VECCALC, 2048, tile);
    LocalTensor<float> result(TPosition::VECOUT, 3072, tile);
    LocalTensor<uint16_t> narrow(TPosition::VECIN, 4096, tile);
    const bool negative = (flags & 1) != 0;
    auto valueBits = values.ReinterpretCast<uint32_t>();
    Duplicate(ones, 1.0f, tile);
    for (uint64_t base = GetBlockIdx() * tile; base < total; base += GetBlockNum() * tile) {
        uint32_t count = total - base < tile ? total - base : tile;
        for (uint32_t lane = 0; lane < count; ++lane) {
            uint64_t index = base + lane, pos = layout.offset(index);
            if (kind == ComplexFloat) complexValue((__gm__ float*)src + 2 * pos, (__gm__ float*)dst + 2 * index, flags);
            else if (kind == ComplexHalf) complexValue((__gm__ half*)src + 2 * pos, (__gm__ half*)dst + 2 * index, flags);
            else if (kind == Half || kind == BF16) {
                const uint16_t bits = ((__gm__ uint16_t*)src)[pos];
                narrow.SetValue(lane, realBits(bits, negative));
            } else if (kind == Float) {
                const uint32_t bits = ((__gm__ uint32_t*)src)[pos];
                valueBits.SetValue(lane, realBits(bits, negative));
            } else {
                values.SetValue(lane, readInteger(src, kind, pos, negative));
            }
        }
        if (kind == ComplexHalf || kind == ComplexFloat) continue;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        if (kind == Half) Cast(values, narrow.ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
        if (kind == BF16) Cast(values, narrow.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Sqrt(roots, values, count);
        PipeBarrier<PIPE_V>();
        Div(result, ones, roots, count);
        PipeBarrier<PIPE_V>();
        if (target == Half) Cast(narrow.ReinterpretCast<half>(), result, RoundMode::CAST_RINT, count);
        if (target == BF16) Cast(narrow.ReinterpretCast<bfloat16_t>(), result, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t lane = 0; lane < count; ++lane) {
            if (target == Float) ((__gm__ float*)dst)[base + lane] = result.GetValue(lane);
            else ((__gm__ uint16_t*)dst)[base + lane] = narrow.GetValue(lane);
        }
    }
}
