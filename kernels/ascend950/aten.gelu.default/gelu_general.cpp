#include "kernel_operator.h"
#include "gelu_layout.h"

using namespace AscendC;

constexpr uint64_t fixedOne = 1ULL << 56;

__aicore__ inline uint64_t fixedMul(uint64_t left, uint64_t right) {
    uint64_t low = (left & 0xffffffffULL) * (right & 0xffffffffULL);
    uint64_t middle = (left >> 32) * (right & 0xffffffffULL) + (low >> 32);
    uint64_t high = (left >> 32) * (right >> 32) + (middle >> 32);
    middle = (middle & 0xffffffffULL) + (left & 0xffffffffULL) * (right >> 32);
    high += middle >> 32;
    return (high << 8) + ((middle & 0xffffffffULL) >> 24) + ((middle >> 23) & 1);
}

__aicore__ inline uint64_t fixedDiv(uint64_t numerator, uint64_t denominator) {
    uint64_t quotient = numerator / denominator;
    uint64_t remainder = numerator % denominator;
    for (int bit = 0; bit < 56; ++bit) {
        quotient <<= 1;
        if (remainder >= denominator - remainder) {
            remainder -= denominator - remainder;
            ++quotient;
        } else {
            remainder <<= 1;
        }
    }
    return quotient + (remainder >= denominator - remainder);
}

__aicore__ inline uint64_t fixedDecay(uint64_t argument) {
    uint32_t shifts = 0;
    while (argument > fixedOne / 2) {
        argument = (argument + 1) >> 1;
        ++shifts;
    }
    uint64_t result = fixedOne;
    for (int order = 18; order > 0; --order) {
        result = fixedOne - (fixedMul(argument, result) + order / 2) / order;
    }
    for (uint32_t step = 0; step < shifts; ++step) result = fixedMul(result, result);
    return result;
}

__aicore__ inline uint64_t geluDoubleBits(uint64_t bits, bool tanhMode) {
    constexpr uint64_t signBit = 1ULL << 63;
    constexpr uint64_t fractionMask = (1ULL << 52) - 1;
    uint64_t sign = bits & signBit;
    uint64_t absolute = bits & ~signBit;
    uint32_t exponent = absolute >> 52;
    if (exponent == 2047) {
        if ((absolute & fractionMask) || sign) return bits | (1ULL << 51);
        return bits;
    }
    if (absolute >= 0x4024000000000000ULL) return sign ? signBit : bits;
    if (exponent < 968) {
        if (exponent > 1) return bits - (1ULL << 52);
        return sign | ((absolute >> 1) + ((absolute & 3) == 3));
    }
    uint64_t significand = (absolute & fractionMask) | (1ULL << 52);
    uint64_t magnitude = exponent >= 1019 ? significand << (exponent - 1019)
                                          : significand >> (1019 - exponent);
    uint64_t square = fixedMul(magnitude, magnitude);
    uint64_t tail;
    if (tanhMode) {
        constexpr uint64_t cubic = 3222055317405948ULL;
        constexpr uint64_t scale = 114987283542926607ULL;
        uint64_t argument = fixedMul(fixedMul(scale, magnitude), fixedOne + fixedMul(cubic, square));
        uint64_t decay = fixedDecay(argument);
        tail = fixedDiv(decay, fixedOne + decay);
    } else {
        constexpr uint64_t normal = 28746820885731650ULL;
        uint64_t density = fixedMul(fixedDecay(square >> 1), normal);
        if (magnitude < 2 * fixedOne) {
            uint64_t series = fixedOne;
            for (int order = 26; order > 0; --order) {
                series = fixedOne + fixedMul(square, series) / (2 * order + 1);
            }
            tail = fixedOne / 2 - fixedMul(fixedMul(magnitude, density), series);
        } else {
            uint64_t fraction = 0;
            for (int order = 100; order > 0; --order) {
                fraction = fixedDiv(static_cast<uint64_t>(order) * fixedOne, magnitude + fraction);
            }
            tail = fixedDiv(density, magnitude + fraction);
        }
    }
    uint64_t probability = sign ? tail : fixedOne - tail;
    if (!probability) return sign;
    if (probability == fixedOne) return bits;
    while (probability < fixedOne / 2) {
        probability <<= 1;
        --exponent;
    }
    uint64_t product = fixedMul(significand << 4, probability);
    if (product < fixedOne) {
        product <<= 1;
        --exponent;
    }
    uint64_t rounded = (product + 7 + ((product >> 4) & 1)) >> 4;
    return sign | ((static_cast<uint64_t>(exponent - 1) << 52) + rounded);
}

template <typename Real>
__aicore__ inline Real negativeExp(Real magnitude) {
    Real reduced = -magnitude * Real(0.00390625);
    Real value = Real(1);
    for (int order = 16; order > 0; --order) {
        value = Real(1) + reduced * value / Real(order);
    }
    for (int step = 0; step < 8; ++step) value *= value;
    return value;
}

template <typename Real>
__aicore__ inline Real evaluateGelu(Real value, bool tanhMode) {
    if (value != value) return value;
    if (value >= Real(10)) return value;
    if (value <= Real(-10)) return value * Real(0);
    Real magnitude = value < Real(0) ? -value : value;
    Real square = magnitude * magnitude;
    if (tanhMode) {
        Real argument = Real(1.5957691216057308) * magnitude *
                        (Real(1) + Real(0.044715) * square);
        Real decay = negativeExp(argument);
        Real numerator = value < Real(0) ? value * decay : value;
        return numerator / (Real(1) + decay);
    }
    Real density = negativeExp(square * Real(0.5)) * Real(0.39894228040143268);
    Real tail;
    if (magnitude < Real(2)) {
        Real series = Real(1);
        for (int order = 26; order > 0; --order) {
            series = Real(1) + square * series / Real(2 * order + 1);
        }
        tail = Real(0.5) - magnitude * density * series;
    } else {
        Real fraction = Real(0);
        for (int order = 100; order > 0; --order) {
            fraction = Real(order) / (magnitude + fraction);
        }
        tail = density / (magnitude + fraction);
    }
    return value * (value < Real(0) ? tail : Real(1) - tail);
}

union FloatBits {
    uint32_t bits;
    float value;
};

__aicore__ inline uint16_t roundedBfloat(float value) {
    FloatBits encoded;
    encoded.value = value;
    uint32_t bits = encoded.bits;
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

template <typename Storage, typename Real, bool IsBfloat = false>
__aicore__ inline void stridedGelu(GM_ADDR input, GM_ADDR output, const GeluLayout &layout) {
    auto source = reinterpret_cast<__gm__ Storage *>(input);
    auto destination = reinterpret_cast<__gm__ Storage *>(output);
    uint64_t blocks = GetBlockNum();
    uint64_t block = GetBlockIdx();
    uint64_t chunks = (layout.total + 63) / 64;
    uint64_t begin = (chunks / blocks * block + (chunks % blocks * block) / blocks) * 64;
    uint64_t end = (chunks / blocks * (block + 1) + (chunks % blocks * (block + 1)) / blocks) * 64;
    if (end > layout.total) end = layout.total;
    for (uint64_t logical = begin; logical < end; ++logical) {
        uint64_t remaining = logical;
        uint64_t srcOffset = 0;
        uint64_t dstOffset = 0;
        for (uint32_t axis = 0; axis < layout.rank; ++axis) {
            uint64_t coordinate = remaining % layout.sizes[axis];
            remaining /= layout.sizes[axis];
            srcOffset += coordinate * layout.inputStrides[axis];
            dstOffset += coordinate * layout.outputStrides[axis];
        }
        if constexpr (sizeof(Storage) == 8) {
            destination[dstOffset] = geluDoubleBits(source[srcOffset], layout.tanhMode != 0);
        } else if constexpr (IsBfloat) {
            FloatBits decoded;
            decoded.bits = static_cast<uint32_t>(source[srcOffset]) << 16;
            destination[dstOffset] = roundedBfloat(evaluateGelu(decoded.value, layout.tanhMode != 0));
        } else {
            Real value = static_cast<Real>(source[srcOffset]);
            destination[dstOffset] = static_cast<Storage>(evaluateGelu(value, layout.tanhMode != 0));
        }
    }
}

extern "C" __global__ __aicore__ void gelu_general(GM_ADDR input, GM_ADDR output, GeluLayout layout) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (layout.dtype == 0) {
        stridedGelu<uint16_t, float, true>(input, output, layout);
    } else if (layout.dtype == 1) {
        stridedGelu<half, float>(input, output, layout);
    } else if (layout.dtype == 2) {
        stridedGelu<float, float>(input, output, layout);
    } else {
        stridedGelu<uint64_t, uint64_t>(input, output, layout);
    }
}
