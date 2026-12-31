#include "kernel_operator.h"
#include "softmax_meta.h"

using namespace AscendC;

union FloatBits {
    uint32_t bits;
    float value;
};

#include "soft_float.h"

__aicore__ inline float DecodeBfloat(uint16_t bits) {
    FloatBits decoded;
    decoded.bits = static_cast<uint32_t>(bits) << 16;
    return decoded.value;
}

__aicore__ inline uint16_t EncodeBfloat(float value) {
    FloatBits encoded;
    encoded.value = value;
    if ((encoded.bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
    return static_cast<uint16_t>((encoded.bits + 0x7fffU + ((encoded.bits >> 16) & 1U)) >> 16);
}

template <typename Acc>
__aicore__ inline Acc ReadElement(GM_ADDR input, int64_t offset, int32_t type) {
    switch (type) {
        case SM_BF16: return DecodeBfloat(reinterpret_cast<__gm__ uint16_t *>(input)[offset]);
        case SM_F16: return static_cast<float>(reinterpret_cast<__gm__ half *>(input)[offset]);
        case SM_F32: return reinterpret_cast<__gm__ float *>(input)[offset];
        case SM_F64: return static_cast<Acc>(SoftFloat::Decode(reinterpret_cast<__gm__ uint64_t *>(input)[offset]));
        case SM_I8: return static_cast<Acc>(reinterpret_cast<__gm__ int8_t *>(input)[offset]);
        case SM_BOOL:
        case SM_U8: return static_cast<Acc>(static_cast<int32_t>(reinterpret_cast<__gm__ uint8_t *>(input)[offset]));
        case SM_I16: return static_cast<Acc>(reinterpret_cast<__gm__ int16_t *>(input)[offset]);
        case SM_I32: return static_cast<Acc>(reinterpret_cast<__gm__ int32_t *>(input)[offset]);
        case SM_I64: return static_cast<Acc>(reinterpret_cast<__gm__ int64_t *>(input)[offset]);
        case SM_U16: return static_cast<Acc>(static_cast<int32_t>(reinterpret_cast<__gm__ uint16_t *>(input)[offset]));
        case SM_U32: return static_cast<Acc>(SoftFloat(reinterpret_cast<__gm__ uint32_t *>(input)[offset]));
        case SM_U64: return static_cast<Acc>(SoftFloat(reinterpret_cast<__gm__ uint64_t *>(input)[offset]));
        case SM_C32: return static_cast<float>(reinterpret_cast<__gm__ half *>(input)[2 * offset]);
        case SM_C64: return reinterpret_cast<__gm__ float *>(input)[2 * offset];
        case SM_C128: return static_cast<Acc>(SoftFloat::Decode(reinterpret_cast<__gm__ uint64_t *>(input)[2 * offset]));
        default: return static_cast<Acc>(0);
    }
}

template <typename Acc>
__aicore__ inline Acc Converted(GM_ADDR input, int64_t offset, const SoftmaxMeta &meta) {
    const Acc value = ReadElement<Acc>(input, offset, meta.sourceType);
    if (meta.resultType == SM_BF16) return DecodeBfloat(EncodeBfloat(static_cast<float>(value)));
    if (meta.resultType == SM_F16) return static_cast<float>(static_cast<half>(static_cast<float>(value)));
    return value;
}

template <typename Acc>
__aicore__ inline void WriteElement(GM_ADDR output, int64_t offset, int32_t type, Acc value) {
    if (type == SM_BF16) {
        reinterpret_cast<__gm__ uint16_t *>(output)[offset] = EncodeBfloat(static_cast<float>(value));
    } else if (type == SM_F16) {
        reinterpret_cast<__gm__ half *>(output)[offset] = static_cast<half>(static_cast<float>(value));
    } else if (type == SM_F64) {
        reinterpret_cast<__gm__ uint64_t *>(output)[offset] = SoftFloat(value).Encode();
    } else {
        reinterpret_cast<__gm__ float *>(output)[offset] = static_cast<float>(value);
    }
}

__aicore__ inline int64_t InputBase(int64_t row, const SoftmaxMeta &meta) {
    int64_t offset = 0;
    for (int32_t index = meta.rank - 1; index >= 0; --index) {
        if (index == meta.axis) continue;
        offset += (row % meta.sizes[index]) * meta.strides[index];
        row /= meta.sizes[index];
    }
    return offset;
}

template <typename Acc>
__aicore__ inline Acc ShiftedExp(Acc value) {
    if (value != value) return value;
    if constexpr (sizeof(Acc) == 4) {
        if (value == 0.0f) return 1.0f;
        if (value < -104.0f) return 0.0f;
        const int32_t power = static_cast<int32_t>(value * 1.4426950408889634f - 0.5f);
        const float remainder = (value - power * 0.693145751953125f) - power * 1.428606765330187e-6f;
        float polynomial = 1.0f / 5040.0f;
        polynomial = 1.0f / 720.0f + remainder * polynomial;
        polynomial = 1.0f / 120.0f + remainder * polynomial;
        polynomial = 1.0f / 24.0f + remainder * polynomial;
        polynomial = 1.0f / 6.0f + remainder * polynomial;
        polynomial = 0.5f + remainder * polynomial;
        polynomial = 1.0f + remainder * (1.0f + remainder * polynomial);
        FloatBits scale;
        scale.bits = static_cast<uint32_t>(power + (power < -126 ? 151 : 127)) << 23;
        return polynomial * scale.value * (power < -126 ? 5.9604644775390625e-8f : 1.0f);
    } else {
        return SoftwareExp(value);
    }
}

template <typename Acc>
__aicore__ inline void GeneralRows(GM_ADDR input, GM_ADDR output, const SoftmaxMeta &meta) {
    constexpr int64_t tileSize = 256;
    const int64_t stride = meta.strides[meta.axis];
    for (int64_t row = GetBlockIdx(); row < meta.rows; row += GetBlockNum()) {
        const int64_t base = InputBase(row, meta);
        const int64_t destination = (row / meta.inner) * meta.width * meta.inner + row % meta.inner;
        Acc maximum = Converted<Acc>(input, base, meta);
        for (int64_t start = 0; start < meta.width; start += tileSize) {
            const int64_t count = meta.width - start < tileSize ? meta.width - start : tileSize;
            for (int64_t lane = 0; lane < count; ++lane) {
                const Acc value = Converted<Acc>(input, base + (start + lane) * stride, meta);
                if (value > maximum || value != value) maximum = value;
            }
        }
        Acc sum = 0;
        Acc correction = 0;
        for (int64_t start = 0; start < meta.width; start += tileSize) {
            const int64_t count = meta.width - start < tileSize ? meta.width - start : tileSize;
            Acc partial = 0;
            for (int64_t lane = 0; lane < count; ++lane) {
                const Acc value = Converted<Acc>(input, base + (start + lane) * stride, meta);
                partial += ShiftedExp(value - maximum);
            }
            const Acc adjusted = partial - correction;
            const Acc next = sum + adjusted;
            correction = (next - sum) - adjusted;
            sum = next;
        }
        const Acc reciprocal = static_cast<Acc>(1) / sum;
        for (int64_t start = 0; start < meta.width; start += tileSize) {
            const int64_t count = meta.width - start < tileSize ? meta.width - start : tileSize;
            for (int64_t lane = 0; lane < count; ++lane) {
                const int64_t column = start + lane;
                const Acc value = Converted<Acc>(input, base + column * stride, meta);
                WriteElement(output, destination + column * meta.inner, meta.resultType,
                             ShiftedExp(value - maximum) * reciprocal);
            }
        }
    }
}

extern "C" __global__ __aicore__ void softmax_general(GM_ADDR input, GM_ADDR output, SoftmaxMeta meta) {
    if (meta.resultType == SM_F64) {
        GeneralRows<SoftFloat>(input, output, meta);
    } else {
        GeneralRows<float>(input, output, meta);
    }
}
