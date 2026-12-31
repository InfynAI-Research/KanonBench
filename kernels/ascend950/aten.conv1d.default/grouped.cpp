#include "kernel_operator.h"
#include "config.h"

using namespace AscendC;

namespace {
struct Geometry {
    int64_t total, outputs, outLength, length, localChannels, groupOutputs;
    int64_t taps, step, pad, spacing, batchStride, channelStride, timeStride;
    int64_t weightOuter, weightInner, weightTap, biasStride;
    int32_t flags;
};

struct SoftDouble {
    uint64_t bits;
    static constexpr uint64_t sign = 1ULL << 63;
    static constexpr uint64_t hidden = 1ULL << 52;
    static constexpr uint64_t infinity = 0x7ff0000000000000ULL;
    static constexpr uint64_t nanBits = 0x7ff8000000000000ULL;

    __aicore__ static inline uint64_t Shift(uint64_t value, int32_t count) {
        if (count <= 0) return value;
        if (count >= 64) return value != 0;
        return (value >> count) | ((value << (64 - count)) != 0);
    }

    __aicore__ static inline SoftDouble Pack(uint64_t polarity, int32_t exponent, uint64_t fraction) {
        if (!fraction) return {polarity};
        if (fraction >= (hidden << 4)) {
            fraction = Shift(fraction, 1);
            ++exponent;
        }
        while (fraction < (hidden << 3) && exponent > 1) {
            fraction <<= 1;
            --exponent;
        }
        if (exponent < 1) {
            fraction = Shift(fraction, 1 - exponent);
            exponent = 1;
        }
        uint64_t rounded = (fraction + 3 + ((fraction >> 3) & 1)) >> 3;
        if (rounded >= (hidden << 1)) {
            rounded >>= 1;
            ++exponent;
        }
        if (exponent >= 2047) return {polarity | infinity};
        return {polarity | ((uint64_t(exponent - 1) << 52) + rounded)};
    }

    __aicore__ inline SoftDouble operator-() const { return {bits ^ sign}; }

    __aicore__ inline SoftDouble operator+(SoftDouble other) const {
        uint64_t large = bits, small = other.bits;
        if ((large & ~sign) < (small & ~sign)) {
            large = other.bits;
            small = bits;
        }
        const uint64_t high = large & ~sign, low = small & ~sign;
        const bool opposite = ((large ^ small) & sign) != 0;
        if (high > infinity || (high == infinity && low == infinity && opposite)) return {nanBits};
        if (high == infinity) return {large};
        if (high == low && opposite) return {0};
        if (!low) return {large};
        int32_t highExp = high >> 52, lowExp = low >> 52;
        uint64_t highMant = ((high & (hidden - 1)) | (highExp ? hidden : 0)) << 3;
        uint64_t lowMant = ((low & (hidden - 1)) | (lowExp ? hidden : 0)) << 3;
        if (!highExp) highExp = 1;
        if (!lowExp) lowExp = 1;
        lowMant = Shift(lowMant, highExp - lowExp);
        return Pack(large & sign, highExp, opposite ? highMant - lowMant : highMant + lowMant);
    }

    __aicore__ inline SoftDouble operator*(SoftDouble other) const {
        uint64_t left = bits & ~sign, right = other.bits & ~sign;
        const uint64_t polarity = (bits ^ other.bits) & sign;
        if (left > infinity || right > infinity) return {nanBits};
        if (left == infinity || right == infinity) {
            if (!left || !right) return {nanBits};
            return {polarity | infinity};
        }
        if (!left || !right) return {polarity};
        int32_t leftExp = left >> 52, rightExp = right >> 52;
        left = (left & (hidden - 1)) | (leftExp ? hidden : 0);
        right = (right & (hidden - 1)) | (rightExp ? hidden : 0);
        if (!leftExp) leftExp = 1;
        if (!rightExp) rightExp = 1;
        while (left < hidden) { left <<= 1; --leftExp; }
        while (right < hidden) { right <<= 1; --rightExp; }
        const uint64_t leftLow = uint32_t(left), rightLow = uint32_t(right);
        const uint64_t lowProduct = leftLow * rightLow;
        const uint64_t middle = (left >> 32) * rightLow + leftLow * (right >> 32) + (lowProduct >> 32);
        const uint64_t upper = (left >> 32) * (right >> 32) + (middle >> 32);
        const uint64_t lower = (middle << 32) | uint32_t(lowProduct);
        const uint64_t fraction = (upper << 15) | Shift(lower, 49);
        return Pack(polarity, leftExp + rightExp - 1023, fraction);
    }
};

template<class T> struct SoftwareDouble { static constexpr bool value = false; };
template<> struct SoftwareDouble<SoftDouble> { static constexpr bool value = true; };

template<class Storage, class Accum, bool IsBfloat = false>
struct Arithmetic {
    __aicore__ static inline Accum Load(__gm__ Storage* data, int64_t index, bool negative) {
        Accum value;
        if constexpr (IsBfloat) {
            union { uint32_t word; float number; } convert;
            convert.word = uint32_t(data[index]) << 16;
            value = convert.number;
        } else if constexpr (SoftwareDouble<Accum>::value) {
            value.bits = data[index];
        } else {
            value = static_cast<Accum>(data[index]);
        }
        return negative ? -value : value;
    }

    __aicore__ static inline Storage Store(Accum value) {
        if constexpr (IsBfloat) {
            union { float number; uint32_t word; } convert;
            convert.number = value;
            if ((convert.word & 0x7fffffffU) > 0x7f800000U) return uint16_t(0x7fc0);
            return uint16_t((convert.word + 0x7fffU + ((convert.word >> 16) & 1)) >> 16);
        } else if constexpr (SoftwareDouble<Accum>::value) {
            return value.bits;
        } else {
            return static_cast<Storage>(value);
        }
    }
};

template<class Storage, class Accum, bool Complex = false, bool IsBfloat = false>
__aicore__ inline void ComputeGrouped(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
                                      const Geometry& shape, TPipe& pipe) {
    using Math = Arithmetic<Storage, Accum, IsBfloat>;
    constexpr int32_t parts = Complex ? 2 : 1;
    constexpr int32_t tile = 512 / (sizeof(Storage) * parts);
    auto inputData = reinterpret_cast<__gm__ Storage*>(input);
    auto weightData = reinterpret_cast<__gm__ Storage*>(weight);
    auto biasData = reinterpret_cast<__gm__ Storage*>(bias);
    GlobalTensor<Storage> result;
    result.SetGlobalBuffer(reinterpret_cast<__gm__ Storage*>(output));
    TBuf<TPosition::VECCALC> staging;
    pipe.InitBuffer(staging, 512);
    auto local = staging.Get<Storage>();
    const int32_t flags = shape.flags;
    const bool negInput = flags & 16, negWeight = flags & 32, negBias = flags & 64;
    const int64_t increment = int64_t(GetBlockNum()) * tile;
    for (int64_t start = int64_t(GetBlockIdx()) * tile; start < shape.total; start += increment) {
        const int32_t count = shape.total - start < tile ? int32_t(shape.total - start) : tile;
        for (int32_t lane = 0; lane < count; ++lane) {
            const int64_t linear = start + lane;
            const int64_t row = linear / shape.outLength;
            const int64_t outChannel = row % shape.outputs;
            const int64_t batch = row / shape.outputs;
            const int64_t groupStart = (outChannel / shape.groupOutputs) * shape.localChannels;
            const int64_t timeStart = (linear % shape.outLength) * shape.step - shape.pad;
            Accum real{}, imag{};
            for (int64_t channel = 0; channel < shape.localChannels; ++channel) {
                const int64_t inputBase = batch * shape.batchStride + (groupStart + channel) * shape.channelStride;
                const int64_t weightBase = outChannel * shape.weightOuter + channel * shape.weightInner;
                for (int64_t tap = 0; tap < shape.taps; ++tap) {
                    const int64_t time = timeStart + tap * shape.spacing;
                    if (time < 0 || time >= shape.length) continue;
                    const int64_t inputIndex = parts * (inputBase + time * shape.timeStride);
                    const int64_t weightIndex = parts * (weightBase + tap * shape.weightTap);
                    const Accum inputReal = Math::Load(inputData, inputIndex, negInput);
                    const Accum weightReal = Math::Load(weightData, weightIndex, negWeight);
                    if constexpr (Complex) {
                        const Accum inputImag = Math::Load(inputData, inputIndex + 1, negInput != bool(flags & 2));
                        const Accum weightImag = Math::Load(weightData, weightIndex + 1, negWeight != bool(flags & 4));
                        real = real + (inputReal * weightReal + -(inputImag * weightImag));
                        imag = imag + (inputReal * weightImag + inputImag * weightReal);
                    } else {
                        real = real + inputReal * weightReal;
                    }
                }
            }
            if (flags & 1) {
                const int64_t biasIndex = outChannel * shape.biasStride * parts;
                real = real + Math::Load(biasData, biasIndex, negBias);
                if constexpr (Complex) {
                    imag = imag + Math::Load(biasData, biasIndex + 1, negBias != bool(flags & 8));
                }
            }
            local.SetValue(lane * parts, Math::Store(real));
            if constexpr (Complex) local.SetValue(lane * parts + 1, Math::Store(imag));
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyExtParams transfer{1, uint32_t(count * parts * sizeof(Storage)), 0, 0, 0};
        DataCopyPad(result[start * parts], local, transfer);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}
}

extern "C" __global__ __aicore__ void grouped_conv(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, int64_t total, int64_t outputs,
    int64_t outLength, int64_t length, int64_t localChannels, int64_t groupOutputs, int64_t taps,
    int64_t step, int64_t pad, int64_t spacing, int64_t batchStride, int64_t channelStride,
    int64_t timeStride, int64_t weightOuter, int64_t weightInner, int64_t weightTap,
    int64_t biasStride, int32_t type, int32_t flags) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    const Geometry shape{total, outputs, outLength, length, localChannels, groupOutputs, taps, step,
                         pad, spacing, batchStride, channelStride, timeStride, weightOuter, weightInner,
                         weightTap, biasStride, flags};
    switch (type) {
        case BF16_DATA: ComputeGrouped<uint16_t, float, false, true>(input, weight, bias, output, shape, pipe); break;
        case HALF_DATA: ComputeGrouped<half, float>(input, weight, bias, output, shape, pipe); break;
        case FLOAT_DATA: ComputeGrouped<float, float>(input, weight, bias, output, shape, pipe); break;
        case DOUBLE_DATA: ComputeGrouped<uint64_t, SoftDouble>(input, weight, bias, output, shape, pipe); break;
        case COMPLEX_HALF_DATA: ComputeGrouped<half, float, true>(input, weight, bias, output, shape, pipe); break;
        case COMPLEX_FLOAT_DATA: ComputeGrouped<float, float, true>(input, weight, bias, output, shape, pipe); break;
        case COMPLEX_DOUBLE_DATA: ComputeGrouped<uint64_t, SoftDouble, true>(input, weight, bias, output, shape, pipe); break;
        case BYTE_DATA:
        case CHAR_DATA: ComputeGrouped<uint8_t, uint32_t>(input, weight, bias, output, shape, pipe); break;
        case SHORT_DATA: ComputeGrouped<uint16_t, uint32_t>(input, weight, bias, output, shape, pipe); break;
        case INT_DATA: ComputeGrouped<uint32_t, uint32_t>(input, weight, bias, output, shape, pipe); break;
        case LONG_DATA: ComputeGrouped<uint64_t, uint64_t>(input, weight, bias, output, shape, pipe); break;
    }
}
