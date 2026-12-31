#pragma once

struct SoftFloat {
    uint64_t mantissa;
    int32_t exponent;
    bool negative;

    __aicore__ inline SoftFloat() : mantissa(0), exponent(0), negative(false) {}

    __aicore__ inline void Normalize() {
        if (!mantissa) {
            exponent = 0;
            negative = false;
            return;
        }
        while (mantissa >= (1ULL << 61)) {
            mantissa = (mantissa >> 1) | (mantissa & 1);
            ++exponent;
        }
        while (mantissa < (1ULL << 60)) {
            mantissa <<= 1;
            --exponent;
        }
    }

    template <typename Integer>
    __aicore__ inline SoftFloat(Integer value) {
        negative = value < 0;
        mantissa = negative ? 0ULL - static_cast<uint64_t>(value) : static_cast<uint64_t>(value);
        exponent = 60;
        Normalize();
    }

    __aicore__ inline SoftFloat(float value) {
        FloatBits raw;
        raw.value = value;
        negative = raw.bits >> 31;
        const int32_t field = (raw.bits >> 23) & 255;
        mantissa = raw.bits & 0x7fffffU;
        exponent = field ? field - 127 : -126;
        if (field == 255) {
            exponent = 4096;
            return;
        }
        if (field) mantissa |= 1ULL << 23;
        mantissa <<= 37;
        Normalize();
    }

    __aicore__ static inline SoftFloat Decode(uint64_t bits) {
        SoftFloat result;
        result.negative = bits >> 63;
        const int32_t field = (bits >> 52) & 2047;
        result.mantissa = bits & 0xfffffffffffffULL;
        if (field == 2047) {
            result.exponent = 4096;
            return result;
        }
        result.exponent = field ? field - 1023 : -1022;
        if (field) result.mantissa |= 1ULL << 52;
        result.mantissa <<= 8;
        result.Normalize();
        return result;
    }

    __aicore__ inline bool Special() const { return exponent == 4096; }
    __aicore__ inline bool Nan() const { return Special() && mantissa != 0; }
    __aicore__ inline bool Zero() const { return !Special() && mantissa == 0; }

    __aicore__ static inline uint64_t Rounded(uint64_t value, int32_t shift) {
        if (shift >= 64) return 0;
        if (shift <= 0) return value;
        const uint64_t high = value >> shift;
        const uint64_t remainder = value & ((1ULL << shift) - 1);
        const uint64_t halfway = 1ULL << (shift - 1);
        return high + (remainder > halfway || (remainder == halfway && (high & 1)));
    }

    __aicore__ inline uint64_t Encode() const {
        const uint64_t sign = static_cast<uint64_t>(negative) << 63;
        if (Nan()) return 0x7ff8000000000000ULL;
        if (exponent > 1023) return sign | 0x7ff0000000000000ULL;
        if (Zero()) return sign;
        if (exponent < -1022) return sign | Rounded(mantissa, 8 - 1022 - exponent);
        return sign | ((static_cast<uint64_t>(exponent + 1022) << 52) + Rounded(mantissa, 8));
    }

    __aicore__ inline explicit operator float() const {
        FloatBits raw;
        const uint32_t sign = static_cast<uint32_t>(negative) << 31;
        if (Nan()) raw.bits = 0x7fc00000U;
        else if (exponent > 127) raw.bits = sign | 0x7f800000U;
        else if (Zero()) raw.bits = sign;
        else if (exponent < -126) raw.bits = sign | Rounded(mantissa, 37 - 126 - exponent);
        else raw.bits = sign | ((static_cast<uint32_t>(exponent + 126) << 23) + Rounded(mantissa, 37));
        return raw.value;
    }

    __aicore__ inline bool operator!=(const SoftFloat &other) const {
        return Nan() || other.Nan() || negative != other.negative ||
               exponent != other.exponent || mantissa != other.mantissa;
    }

    __aicore__ inline bool operator>(const SoftFloat &other) const {
        if (Nan() || other.Nan()) return false;
        if (negative != other.negative) return !negative;
        if (Zero()) return other.negative;
        if (other.Zero()) return !negative;
        if (exponent != other.exponent) return negative ? exponent < other.exponent : exponent > other.exponent;
        return negative ? mantissa < other.mantissa : mantissa > other.mantissa;
    }

    __aicore__ inline SoftFloat operator+(const SoftFloat &other) const {
        if (Nan() || other.Nan() || (Special() && other.Special() && negative != other.negative))
            return Decode(0x7ff8000000000000ULL);
        if (Special() || other.Zero()) return *this;
        if (other.Special() || Zero()) return other;
        const bool swap = exponent < other.exponent || (exponent == other.exponent && mantissa < other.mantissa);
        SoftFloat result = swap ? other : *this;
        const SoftFloat small = swap ? *this : other;
        const int32_t shift = result.exponent - small.exponent;
        const uint64_t aligned = shift >= 64 ? 0 : small.mantissa >> shift;
        result.mantissa = result.negative == small.negative ? result.mantissa + aligned : result.mantissa - aligned;
        result.Normalize();
        return result;
    }

    __aicore__ inline SoftFloat operator-(const SoftFloat &other) const {
        SoftFloat opposite = other;
        if (!opposite.Zero()) opposite.negative = !opposite.negative;
        return *this + opposite;
    }

    __aicore__ inline SoftFloat &operator+=(const SoftFloat &other) {
        *this = *this + other;
        return *this;
    }

    __aicore__ inline SoftFloat operator*(const SoftFloat &other) const {
        if (Nan() || other.Nan() || (Special() && other.Zero()) || (Zero() && other.Special()))
            return Decode(0x7ff8000000000000ULL);
        SoftFloat result;
        result.negative = negative != other.negative;
        if (Special() || other.Special()) {
            result.exponent = 4096;
            return result;
        }
        if (Zero() || other.Zero()) return SoftFloat();
        const uint64_t leftHigh = mantissa >> 30;
        const uint64_t rightHigh = other.mantissa >> 30;
        const uint64_t leftLow = mantissa & 0x3fffffffULL;
        const uint64_t rightLow = other.mantissa & 0x3fffffffULL;
        const uint64_t middle = leftHigh * rightLow + leftLow * rightHigh + ((leftLow * rightLow) >> 30);
        result.mantissa = leftHigh * rightHigh + (middle >> 30);
        result.exponent = exponent + other.exponent;
        result.Normalize();
        return result;
    }

    __aicore__ inline SoftFloat operator/(const SoftFloat &other) const {
        if (Nan() || other.Nan() || (Zero() && other.Zero()) || (Special() && other.Special()))
            return Decode(0x7ff8000000000000ULL);
        SoftFloat result;
        result.negative = negative != other.negative;
        if (Special() || other.Zero()) {
            result.exponent = 4096;
            return result;
        }
        if (Zero() || other.Special()) return SoftFloat();
        uint64_t remainder = mantissa;
        for (int32_t bit = 60; bit >= 0; --bit) {
            if (remainder >= other.mantissa) {
                remainder -= other.mantissa;
                result.mantissa |= 1ULL << bit;
            }
            remainder <<= 1;
        }
        result.exponent = exponent - other.exponent;
        result.Normalize();
        return result;
    }
};

__aicore__ inline SoftFloat SoftwareExp(SoftFloat value) {
    if (value.Nan()) return value;
    if (value.Zero()) return SoftFloat(1);
    if (value.Special() || value.exponent >= 10) return SoftFloat();
    const SoftFloat logTwo = SoftFloat::Decode(0x3fe62e42fefa39efULL);
    const int32_t power = static_cast<int32_t>(static_cast<float>(value) * 1.4426950408889634f - 0.5f);
    const SoftFloat remainder = value - SoftFloat(power) * logTwo;
    SoftFloat polynomial(1);
    for (int32_t degree = 16; degree > 0; --degree) {
        polynomial = SoftFloat(1) + remainder * polynomial / SoftFloat(degree);
    }
    polynomial.exponent += power;
    return polynomial;
}
