#pragma once
#include <stdint.h>

class Binary64 {
    static constexpr uint64_t signMask = 1ULL << 63;
    static constexpr uint64_t hidden = 1ULL << 52;
    static constexpr uint64_t fractionMask = hidden - 1;
    static constexpr uint64_t infinity = 0x7ff0000000000000ULL;
    static constexpr uint64_t quietNan = 0x7ff8000000000000ULL;
    uint64_t bits;

    __aicore__ static inline uint64_t shiftSticky(uint64_t value, unsigned shift) {
        if (!shift) return value;
        if (shift >= 64) return value != 0;
        return (value >> shift) | ((value << (64 - shift)) != 0);
    }

    __aicore__ static inline int unpack(uint64_t magnitude, uint64_t& mantissa) {
        int exponent = static_cast<int>(magnitude >> 52);
        mantissa = magnitude & fractionMask;
        if (exponent) {
            mantissa |= hidden;
        } else {
            exponent = 1;
            while (mantissa && mantissa < hidden) {
                mantissa <<= 1;
                --exponent;
            }
        }
        return exponent;
    }

    __aicore__ static inline Binary64 pack(uint64_t sign, int exponent, uint64_t extended) {
        if (!extended) return Binary64(sign);
        if (exponent < 1) {
            extended = shiftSticky(extended, 1 - exponent);
            exponent = 1;
        }
        uint64_t mantissa = extended >> 3;
        const uint64_t remainder = extended & 7;
        if (remainder > 4 || (remainder == 4 && (mantissa & 1))) ++mantissa;
        if (mantissa >= (hidden << 1)) {
            mantissa >>= 1;
            ++exponent;
        }
        if (exponent >= 2047) return Binary64(sign | infinity);
        if (mantissa < hidden) return Binary64(sign | mantissa);
        return Binary64(sign | (static_cast<uint64_t>(exponent) << 52) | (mantissa & fractionMask));
    }

public:
    __aicore__ inline Binary64(uint64_t value = 0) : bits(value) {}
    __aicore__ inline explicit operator uint64_t() const { return bits; }
    __aicore__ inline Binary64 operator-() const { return Binary64(bits ^ signMask); }

    __aicore__ inline Binary64 operator+(Binary64 other) const {
        uint64_t upper = bits;
        uint64_t lower = other.bits;
        if ((upper & ~signMask) < (lower & ~signMask)) {
            upper = other.bits;
            lower = bits;
        }
        const uint64_t large = upper & ~signMask;
        const uint64_t small = lower & ~signMask;
        const uint64_t sign = upper & signMask;
        const bool subtract = ((upper ^ lower) & signMask) != 0;
        if (large > infinity || (large == infinity && small == infinity && subtract)) return Binary64(quietNan);
        if (large == infinity) return Binary64(upper);
        if (!small) return Binary64(large ? upper : (upper & lower));
        if (subtract && large == small) return Binary64(0);
        uint64_t largeMantissa, smallMantissa;
        int exponent = unpack(large, largeMantissa);
        const int smallExponent = unpack(small, smallMantissa);
        largeMantissa <<= 3;
        smallMantissa = shiftSticky(smallMantissa << 3, exponent - smallExponent);
        uint64_t extended = subtract ? largeMantissa - smallMantissa : largeMantissa + smallMantissa;
        if (extended >= (hidden << 4)) {
            extended = shiftSticky(extended, 1);
            ++exponent;
        }
        while (extended && extended < (hidden << 3)) {
            extended <<= 1;
            --exponent;
        }
        return pack(sign, exponent, extended);
    }

    __aicore__ inline Binary64 operator-(Binary64 other) const { return *this + (-other); }
    __aicore__ inline Binary64& operator+=(Binary64 other) {
        bits = (*this + other).bits;
        return *this;
    }

    __aicore__ inline Binary64 operator*(Binary64 other) const {
        const uint64_t sign = (bits ^ other.bits) & signMask;
        const uint64_t left = bits & ~signMask;
        const uint64_t right = other.bits & ~signMask;
        if (left > infinity || right > infinity) return Binary64(quietNan);
        if (left == infinity || right == infinity) {
            if (!left || !right) return Binary64(quietNan);
            return Binary64(sign | infinity);
        }
        if (!left || !right) return Binary64(sign);
        uint64_t leftMantissa, rightMantissa;
        int exponent = unpack(left, leftMantissa) + unpack(right, rightMantissa) - 1023;
        const uint64_t leftLow = leftMantissa & 0xffffffffULL;
        const uint64_t leftHigh = leftMantissa >> 32;
        const uint64_t rightLow = rightMantissa & 0xffffffffULL;
        const uint64_t rightHigh = rightMantissa >> 32;
        const uint64_t lowProduct = leftLow * rightLow;
        const uint64_t middle = leftLow * rightHigh + leftHigh * rightLow + (lowProduct >> 32);
        const uint64_t high = leftHigh * rightHigh + (middle >> 32);
        const uint64_t low = (middle << 32) | (lowProduct & 0xffffffffULL);
        const unsigned shift = (high & (1ULL << 41)) ? 50 : 49;
        if (shift == 50) ++exponent;
        const uint64_t extended = (high << (64 - shift)) | shiftSticky(low, shift);
        return pack(sign, exponent, extended);
    }
};
