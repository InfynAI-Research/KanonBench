#include "kernel_operator.h"

using namespace AscendC;

namespace {
struct Strides {
    int64_t count, rows, width, columns;
    int64_t leftBatch, leftRow, leftK, rightBatch, rightK, rightColumn;
    int32_t flags;
};

__aicore__ inline float FromBf16(uint16_t value) {
    union Bits { uint32_t raw; float value; };
    Bits bits;
    bits.raw = static_cast<uint32_t>(value) << 16;
    return bits.value;
}

__aicore__ inline uint16_t ToBf16(float value) {
    union Bits { uint32_t raw; float value; };
    Bits bits;
    bits.value = value;
    if ((bits.raw & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits.raw >> 16) | 0x40U);
    }
    return static_cast<uint16_t>((bits.raw + 0x7fffU + ((bits.raw >> 16) & 1U)) >> 16);
}

struct Binary64 {
    static constexpr uint64_t Sign = 1ULL << 63;
    static constexpr uint64_t Hidden = 1ULL << 52;
    static constexpr uint64_t Infinity = 0x7ff0000000000000ULL;
    static constexpr uint64_t Nan = 0x7ff8000000000000ULL;
    uint64_t bits;

    __aicore__ inline Binary64(uint64_t raw = 0) : bits(raw) {}
    __aicore__ inline explicit operator uint64_t() const { return bits; }
    __aicore__ inline Binary64 operator-() const { return Binary64(bits ^ Sign); }

    __aicore__ static inline uint64_t ShiftSticky(uint64_t value, int32_t shift) {
        if (shift <= 0) return value;
        if (shift >= 64) return value != 0;
        return (value >> shift) | ((value << (64 - shift)) != 0);
    }

    __aicore__ static inline uint64_t Unpack(uint64_t magnitude, int32_t& exponent) {
        exponent = static_cast<int32_t>(magnitude >> 52);
        uint64_t fraction = magnitude & (Hidden - 1);
        if (exponent) return fraction | Hidden;
        exponent = 1;
        while (fraction && fraction < Hidden) {
            fraction <<= 1;
            --exponent;
        }
        return fraction;
    }

    __aicore__ static inline Binary64 Pack(uint64_t sign, int32_t exponent, uint64_t fraction) {
        if (!fraction) return Binary64(sign);
        if (fraction >= (Hidden << 4)) {
            fraction = ShiftSticky(fraction, 1);
            ++exponent;
        }
        while (fraction < (Hidden << 3)) {
            fraction <<= 1;
            --exponent;
        }
        if (exponent <= 0) {
            fraction = ShiftSticky(fraction, 1 - exponent);
            exponent = 1;
        }
        fraction = (fraction + 3 + ((fraction >> 3) & 1)) >> 3;
        if (fraction >= (Hidden << 1)) {
            fraction >>= 1;
            ++exponent;
        }
        if (exponent >= 2047) return Binary64(sign | Infinity);
        return Binary64(sign | ((static_cast<uint64_t>(exponent - 1) << 52) + fraction));
    }

    __aicore__ inline Binary64 operator+(Binary64 other) const {
        uint64_t large = bits;
        uint64_t small = other.bits;
        if ((large & ~Sign) < (small & ~Sign)) {
            large = other.bits;
            small = bits;
        }
        const uint64_t magnitude = large & ~Sign;
        const uint64_t lesser = small & ~Sign;
        const bool subtract = ((large ^ small) & Sign) != 0;
        if (magnitude > Infinity || (lesser == Infinity && subtract)) return Binary64(Nan);
        if (!magnitude) return Binary64(large & small & Sign);
        if (magnitude == Infinity || !lesser) return Binary64(large);
        if (subtract && magnitude == lesser) return Binary64(0);
        int32_t exponent, smallExponent;
        const uint64_t first = Unpack(magnitude, exponent) << 3;
        const uint64_t second = Unpack(lesser, smallExponent) << 3;
        const uint64_t aligned = ShiftSticky(second, exponent - smallExponent);
        return Pack(large & Sign, exponent, subtract ? first - aligned : first + aligned);
    }

    __aicore__ inline Binary64 operator-(Binary64 other) const { return *this + (-other); }
    __aicore__ inline Binary64& operator+=(Binary64 other) {
        bits = (*this + other).bits;
        return *this;
    }

    __aicore__ inline Binary64 operator*(Binary64 other) const {
        const uint64_t sign = (bits ^ other.bits) & Sign;
        const uint64_t left = bits & ~Sign;
        const uint64_t right = other.bits & ~Sign;
        if (left > Infinity || right > Infinity) return Binary64(Nan);
        if (left == Infinity || right == Infinity) {
            return Binary64(!left || !right ? Nan : sign | Infinity);
        }
        if (!left || !right) return Binary64(sign);
        int32_t leftExponent, rightExponent;
        const uint64_t first = Unpack(left, leftExponent);
        const uint64_t second = Unpack(right, rightExponent);
        const uint64_t lowFirst = first & 0xffffffffULL;
        const uint64_t lowSecond = second & 0xffffffffULL;
        const uint64_t highFirst = first >> 32;
        const uint64_t highSecond = second >> 32;
        const uint64_t lowProduct = lowFirst * lowSecond;
        const uint64_t middle = highFirst * lowSecond + lowFirst * highSecond + (lowProduct >> 32);
        const uint64_t upper = highFirst * highSecond + (middle >> 32);
        const uint64_t lower = (middle << 32) | (lowProduct & 0xffffffffULL);
        const uint64_t fraction = (upper << 15) | ShiftSticky(lower, 49);
        return Pack(sign, leftExponent + rightExponent - 1023, fraction);
    }
};

template <typename Storage, typename Accumulator, bool IsBf16, bool IsComplex>
__aicore__ inline void Compute(GM_ADDR left, GM_ADDR right, GM_ADDR result, const Strides& shape) {
    constexpr int32_t components = IsComplex ? 2 : 1;
    constexpr int32_t tileSize = 32;
    auto leftPtr = reinterpret_cast<__gm__ Storage*>(left);
    auto rightPtr = reinterpret_cast<__gm__ Storage*>(right);
    GlobalTensor<uint8_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(result));
    TPipe pipe;
    TBuf<QuePosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, tileSize * components * sizeof(Storage));
    auto values = scratch.Get<Storage>();
    auto bytes = scratch.Get<uint8_t>();
    const int64_t tileCount = 1 + (shape.count - 1) / tileSize;
    for (int64_t tile = GetBlockIdx(); tile < tileCount; tile += GetBlockNum()) {
        const int64_t begin = tile * tileSize;
        const int32_t active = shape.count - begin < tileSize ?
            static_cast<int32_t>(shape.count - begin) : tileSize;
        for (int32_t lane = 0; lane < active; ++lane) {
            const int64_t index = begin + lane;
            const int64_t flatRow = index / shape.columns;
            const int64_t column = index % shape.columns;
            const int64_t batch = flatRow / shape.rows;
            const int64_t row = flatRow % shape.rows;
            const int64_t leftBase = shape.width ? batch * shape.leftBatch + row * shape.leftRow : 0;
            const int64_t rightBase = shape.width ? batch * shape.rightBatch + column * shape.rightColumn : 0;
            Accumulator real = 0;
            Accumulator imag = 0;
            for (int64_t inner = 0; inner < shape.width; ++inner) {
                const int64_t leftIndex = (leftBase + inner * shape.leftK) * components;
                const int64_t rightIndex = (rightBase + inner * shape.rightK) * components;
                Accumulator first, second;
                if constexpr (IsBf16) {
                    first = FromBf16(leftPtr[leftIndex]);
                    second = FromBf16(rightPtr[rightIndex]);
                } else {
                    first = static_cast<Accumulator>(leftPtr[leftIndex]);
                    second = static_cast<Accumulator>(rightPtr[rightIndex]);
                }
                if constexpr (IsComplex) {
                    Accumulator firstImag = leftPtr[leftIndex + 1];
                    Accumulator secondImag = rightPtr[rightIndex + 1];
                    if (shape.flags & 1) firstImag = -firstImag;
                    if (shape.flags & 2) secondImag = -secondImag;
                    real += first * second - firstImag * secondImag;
                    imag += first * secondImag + firstImag * second;
                } else {
                    real += first * second;
                }
            }
            if (shape.width && (((shape.flags >> 2) ^ (shape.flags >> 3)) & 1)) {
                real = -real;
                imag = -imag;
            }
            if constexpr (IsBf16) {
                values.SetValue(lane, ToBf16(real));
            } else {
                values.SetValue(lane * components, static_cast<Storage>(real));
                if constexpr (IsComplex) values.SetValue(lane * components + 1, static_cast<Storage>(imag));
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyExtParams params{1, static_cast<uint32_t>(active * components * sizeof(Storage)), 0, 0, 0};
        DataCopyPad(output[begin * components * sizeof(Storage)], bytes, params);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}
}

extern "C" __global__ __aicore__ void strided_bmm(GM_ADDR left, GM_ADDR right, GM_ADDR result,
    int64_t count, int64_t rows, int64_t width, int64_t columns,
    int64_t leftBatch, int64_t leftRow, int64_t leftK, int64_t rightBatch,
    int64_t rightK, int64_t rightColumn, int32_t type, int32_t flags) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const Strides shape{count, rows, width, columns, leftBatch, leftRow, leftK,
                        rightBatch, rightK, rightColumn, flags};
    switch (type) {
        case 0: Compute<uint16_t, float, true, false>(left, right, result, shape); break;
        case 1: Compute<half, float, false, false>(left, right, result, shape); break;
        case 2: Compute<float, float, false, false>(left, right, result, shape); break;
        case 3: Compute<uint64_t, Binary64, false, false>(left, right, result, shape); break;
        case 4: Compute<float, float, false, true>(left, right, result, shape); break;
        case 5: Compute<uint64_t, Binary64, false, true>(left, right, result, shape); break;
        case 6: Compute<uint8_t, uint32_t, false, false>(left, right, result, shape); break;
        case 7: Compute<int8_t, uint32_t, false, false>(left, right, result, shape); break;
        case 8: Compute<int16_t, uint32_t, false, false>(left, right, result, shape); break;
        case 9: Compute<int32_t, uint32_t, false, false>(left, right, result, shape); break;
        case 10: Compute<int64_t, uint64_t, false, false>(left, right, result, shape); break;
    }
}
