#include "kernel_operator.h"

using namespace AscendC;

namespace {
struct BmmLayout {
    int64_t batches, rows, width, columns;
    int64_t leftBatch, leftRow, leftInner;
    int64_t rightBatch, rightInner, rightCol;
    int32_t flags;
};

template <typename Storage, typename Acc>
__aicore__ inline Acc ReadValue(__gm__ Storage* source, int64_t index) {
    return static_cast<Acc>(source[index]);
}

template <>
__aicore__ inline float ReadValue<bfloat16_t, float>(__gm__ bfloat16_t* source, int64_t index) {
    const bfloat16_t value = source[index];
    return AscendC::ToFloat(value);
}

template <typename Storage, typename Acc>
__aicore__ inline void WriteValue(__gm__ Storage* output, int64_t index, Acc value) {
    output[index] = static_cast<Storage>(value);
}

template <>
__aicore__ inline void WriteValue<bfloat16_t, float>(__gm__ bfloat16_t* output, int64_t index, float value) {
    output[index] = AscendC::ToBfloat16(value);
}

struct Soft64 {
    static constexpr uint64_t signBit = 1ULL << 63;
    static constexpr uint64_t hidden = 1ULL << 52;
    static constexpr uint64_t infinity = 0x7ff0000000000000ULL;
    static constexpr uint64_t quietNan = 0x7ff8000000000000ULL;
    uint64_t bits;

    __aicore__ inline Soft64(uint64_t raw) : bits(raw) {}
    __aicore__ inline explicit operator uint64_t() const { return bits; }
    __aicore__ inline Soft64 operator-() const { return Soft64(bits ^ signBit); }

    __aicore__ static inline uint64_t ShiftSticky(uint64_t value, int32_t shift) {
        if (shift == 0) return value;
        if (shift >= 64) return value != 0;
        return (value >> shift) | ((value << (64 - shift)) != 0);
    }

    __aicore__ static inline uint64_t Unpack(uint64_t magnitude, int32_t& exponent) {
        exponent = static_cast<int32_t>(magnitude >> 52);
        uint64_t fraction = magnitude & (hidden - 1);
        if (exponent != 0) return fraction | hidden;
        exponent = 1;
        while (fraction != 0 && fraction < hidden) {
            fraction <<= 1;
            --exponent;
        }
        return fraction;
    }

    __aicore__ static inline Soft64 Pack(uint64_t sign, int32_t exponent, uint64_t fraction) {
        if (fraction == 0) return Soft64(sign);
        if (fraction >= (hidden << 4)) {
            fraction = ShiftSticky(fraction, 1);
            ++exponent;
        }
        while (fraction < (hidden << 3) && exponent > 1) {
            fraction <<= 1;
            --exponent;
        }
        if (exponent < 1) {
            fraction = ShiftSticky(fraction, 1 - exponent);
            exponent = 1;
        }
        uint64_t rounded = fraction >> 3;
        const uint64_t remainder = fraction & 7;
        if (remainder > 4 || (remainder == 4 && (rounded & 1))) ++rounded;
        if (rounded >= (hidden << 1)) {
            rounded >>= 1;
            ++exponent;
        }
        if (exponent >= 2047) return Soft64(sign | infinity);
        return Soft64(sign | ((static_cast<uint64_t>(exponent - 1) << 52) + rounded));
    }

    __aicore__ inline Soft64 operator+(Soft64 other) const {
        uint64_t larger = bits;
        uint64_t smaller = other.bits;
        if ((larger & ~signBit) < (smaller & ~signBit)) {
            larger = other.bits;
            smaller = bits;
        }
        const uint64_t high = larger & ~signBit;
        const uint64_t low = smaller & ~signBit;
        const bool subtract = ((larger ^ smaller) & signBit) != 0;
        if (high > infinity || (high == infinity && low == infinity && subtract)) return Soft64(quietNan);
        if (high == infinity) return Soft64(larger);
        if (high == low && subtract) return Soft64(0);
        if (low == 0) return Soft64(larger);
        int32_t highExponent, lowExponent;
        const uint64_t highFraction = Unpack(high, highExponent) << 3;
        const uint64_t lowFraction = Unpack(low, lowExponent) << 3;
        const uint64_t aligned = ShiftSticky(lowFraction, highExponent - lowExponent);
        return Pack(larger & signBit, highExponent, subtract ? highFraction - aligned : highFraction + aligned);
    }

    __aicore__ inline Soft64 operator-(Soft64 other) const { return *this + (-other); }
    __aicore__ inline void operator+=(Soft64 other) { bits = (*this + other).bits; }

    __aicore__ inline Soft64 operator*(Soft64 other) const {
        const uint64_t sign = (bits ^ other.bits) & signBit;
        const uint64_t left = bits & ~signBit;
        const uint64_t right = other.bits & ~signBit;
        if (left > infinity || right > infinity) return Soft64(quietNan);
        if (left == infinity || right == infinity) {
            return Soft64(left == 0 || right == 0 ? quietNan : sign | infinity);
        }
        if (left == 0 || right == 0) return Soft64(sign);
        int32_t leftExponent, rightExponent;
        const uint64_t leftFraction = Unpack(left, leftExponent);
        const uint64_t rightFraction = Unpack(right, rightExponent);
        const uint64_t leftLow = leftFraction & 0xffffffffULL;
        const uint64_t rightLow = rightFraction & 0xffffffffULL;
        const uint64_t leftHigh = leftFraction >> 32;
        const uint64_t rightHigh = rightFraction >> 32;
        const uint64_t bottom = leftLow * rightLow;
        const uint64_t middle = leftHigh * rightLow + leftLow * rightHigh + (bottom >> 32);
        const uint64_t top = leftHigh * rightHigh + (middle >> 32);
        const uint64_t sticky = ((bottom & 0xffffffffULL) | (middle & 0x1ffffULL)) != 0;
        const uint64_t product = (top << 15) | ((middle & 0xffffffffULL) >> 17) | sticky;
        return Pack(sign, leftExponent + rightExponent - 1023, product);
    }
};

template <typename Storage, typename Acc, bool complexValues = false>
__aicore__ inline void Contract(GM_ADDR leftAddr, GM_ADDR rightAddr, GM_ADDR outputAddr, const BmmLayout& layout) {
    auto left = reinterpret_cast<__gm__ Storage*>(leftAddr);
    auto right = reinterpret_cast<__gm__ Storage*>(rightAddr);
    auto output = reinterpret_cast<__gm__ Storage*>(outputAddr);
    constexpr int64_t components = complexValues ? 2 : 1;
    constexpr int64_t outputTile = 16;
    constexpr int64_t innerTile = 64;
    const int64_t total = layout.batches * layout.rows * layout.columns;
    const int64_t tiles = (total - 1) / outputTile + 1;
    const int64_t cores = GetBlockNum();
    const int64_t core = GetBlockIdx();
    const int64_t quota = tiles / cores;
    const int64_t extra = tiles % cores;
    const int64_t begin = core * quota + (core < extra ? core : extra);
    const int64_t end = begin + quota + (core < extra);
    for (int64_t tile = begin; tile < end; ++tile) {
        const int64_t first = tile * outputTile;
        const int64_t valid = total - first < outputTile ? total - first : outputTile;
        for (int64_t lane = 0; lane < valid; ++lane) {
            const int64_t position = first + lane;
            const int64_t flatRow = position / layout.columns;
            const int64_t column = position % layout.columns;
            const int64_t batch = flatRow / layout.rows;
            const int64_t row = flatRow % layout.rows;
            const int64_t leftBase = batch * layout.leftBatch + row * layout.leftRow;
            const int64_t rightBase = batch * layout.rightBatch + column * layout.rightCol;
            Acc real = 0;
            Acc imaginary = 0;
            for (int64_t offset = 0; offset < layout.width;) {
                const int64_t remaining = layout.width - offset;
                const int64_t count = remaining < innerTile ? remaining : innerTile;
                for (int64_t inner = 0; inner < count; ++inner) {
                    const int64_t leftIndex = components * (leftBase + (offset + inner) * layout.leftInner);
                    const int64_t rightIndex = components * (rightBase + (offset + inner) * layout.rightInner);
                    Acc leftReal = ReadValue<Storage, Acc>(left, leftIndex);
                    Acc rightReal = ReadValue<Storage, Acc>(right, rightIndex);
                    if (layout.flags & 4) leftReal = -leftReal;
                    if (layout.flags & 8) rightReal = -rightReal;
                    if constexpr (complexValues) {
                        Acc leftImag = ReadValue<Storage, Acc>(left, leftIndex + 1);
                        Acc rightImag = ReadValue<Storage, Acc>(right, rightIndex + 1);
                        if (layout.flags & 1) leftImag = -leftImag;
                        if (layout.flags & 2) rightImag = -rightImag;
                        if (layout.flags & 4) leftImag = -leftImag;
                        if (layout.flags & 8) rightImag = -rightImag;
                        real += leftReal * rightReal - leftImag * rightImag;
                        imaginary += leftReal * rightImag + leftImag * rightReal;
                    } else {
                        real += leftReal * rightReal;
                    }
                }
                offset += count;
            }
            WriteValue<Storage, Acc>(output, position * components, real);
            if constexpr (complexValues) {
                WriteValue<Storage, Acc>(output, position * components + 1, imaginary);
            }
        }
    }
}
}

extern "C" __global__ __aicore__ void general_bmm(GM_ADDR left, GM_ADDR right, GM_ADDR output,
    int64_t batches, int64_t rows, int64_t width, int64_t columns,
    int64_t leftBatch, int64_t leftRow, int64_t leftInner,
    int64_t rightBatch, int64_t rightInner, int64_t rightCol, int32_t type, int32_t flags) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const BmmLayout layout{batches, rows, width, columns, leftBatch, leftRow, leftInner,
                        rightBatch, rightInner, rightCol, flags};
    switch (type) {
        case 0: Contract<bfloat16_t, float>(left, right, output, layout); break;
        case 1: Contract<half, float>(left, right, output, layout); break;
        case 2: Contract<float, float>(left, right, output, layout); break;
        case 3: Contract<uint64_t, Soft64>(left, right, output, layout); break;
        case 4: Contract<float, float, true>(left, right, output, layout); break;
        case 5: Contract<uint64_t, Soft64, true>(left, right, output, layout); break;
        case 6: Contract<uint8_t, uint32_t>(left, right, output, layout); break;
        case 7: Contract<int8_t, uint32_t>(left, right, output, layout); break;
        case 8: Contract<int16_t, uint32_t>(left, right, output, layout); break;
        case 9: Contract<int32_t, uint32_t>(left, right, output, layout); break;
        case 10: Contract<int64_t, uint64_t>(left, right, output, layout); break;
    }
}
