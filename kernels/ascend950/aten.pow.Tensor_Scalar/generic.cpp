#include "kernel_operator.h"
#include "lib/math/atan.h"
#include "lib/math/sin.h"
#include "lib/math/cos.h"

using namespace AscendC;

namespace {
enum Type : uint32_t {
    Byte = 0, Char = 1, Short = 2, Int = 3, Long = 4, Half = 5, Float = 6,
    Double = 7, ComplexHalf = 8, ComplexFloat = 9, ComplexDouble = 10,
    Bool = 11, BFloat16 = 15, UInt16 = 27, UInt32 = 28, UInt64 = 29
};

template <typename Value>
__aicore__ inline Value Read(GM_ADDR address, int64_t offset) {
    return reinterpret_cast<__gm__ Value *>(address)[offset];
}

template <typename Value>
__aicore__ inline void Write(GM_ADDR address, int64_t offset, Value value) {
    reinterpret_cast<__gm__ Value *>(address)[offset] = value;
}

__aicore__ inline uint64_t ReadInteger(GM_ADDR input, int64_t offset, uint32_t type) {
    switch (type) {
        case Bool:
        case Byte: return Read<uint8_t>(input, offset);
        case Char: return Read<int8_t>(input, offset);
        case Short: return Read<int16_t>(input, offset);
        case Int: return Read<int32_t>(input, offset);
        case UInt16: return Read<uint16_t>(input, offset);
        case UInt32: return Read<uint32_t>(input, offset);
        default: return Read<uint64_t>(input, offset);
    }
}

__aicore__ inline void WriteInteger(GM_ADDR output, int64_t offset, uint32_t type, uint64_t value) {
    switch (type) {
        case Bool:
        case Byte:
        case Char: Write<uint8_t>(output, offset, value); break;
        case Short:
        case UInt16: Write<uint16_t>(output, offset, value); break;
        case Int:
        case UInt32: Write<uint32_t>(output, offset, value); break;
        default: Write<uint64_t>(output, offset, value); break;
    }
}

template <typename Value>
__aicore__ inline Value IntegerPower(Value base, uint64_t exponent) {
    Value result = 1;
    while (exponent != 0) {
        if (exponent & 1) result *= base;
        exponent >>= 1;
        if (exponent) base *= base;
    }
    return result;
}

__aicore__ inline float ReadReal(GM_ADDR input, int64_t offset, uint32_t type) {
    switch (type) {
        case Half:
        case ComplexHalf: return static_cast<float>(Read<half>(input, offset));
        case BFloat16: return AscendC::Cast(Read<bfloat16_t>(input, offset));
        case Float:
        case ComplexFloat: return Read<float>(input, offset);
        case UInt64: {
            const uint64_t value = Read<uint64_t>(input, offset);
            return static_cast<float>(static_cast<int64_t>(value >> 1)) * 2.0f + static_cast<float>(static_cast<int32_t>(value & 1));
        }
        default: return static_cast<float>(static_cast<int64_t>(ReadInteger(input, offset, type)));
    }
}

__aicore__ inline void WriteReal(GM_ADDR output, int64_t offset, uint32_t type, float value) {
    switch (type) {
        case Half:
        case ComplexHalf: Write<half>(output, offset, static_cast<half>(static_cast<float>(value))); break;
        case BFloat16: Write<bfloat16_t>(output, offset, AscendC::Cast(value)); break;
        case Float:
        case ComplexFloat: Write<float>(output, offset, static_cast<float>(value)); break;
        default: break;
    }
}

enum class MathOp { Log, Exp, Atan, Sin, Cos };

template <MathOp operation>
__aicore__ inline float Evaluate(float value) {
    LocalTensor<float> source(TPosition::VECCALC, 0, 64);
    LocalTensor<float> result(TPosition::VECCALC, 256, 64);
    LocalTensor<uint8_t> scratch(TPosition::VECCALC, 512, 32768);
    Duplicate(source, value, 64);
    PipeBarrier<PIPE_V>();
    if constexpr (operation == MathOp::Log) {
        Ln(result, source, 64);
    } else if constexpr (operation == MathOp::Exp) {
        Exp(result, source, 64);
    } else if constexpr (operation == MathOp::Atan) {
        Atan<float>(result, source, scratch, 64);
    } else if constexpr (operation == MathOp::Sin) {
        Sin<float>(result, source, scratch, 64);
    } else {
        Cos<float>(result, source, scratch, 64);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const float answer = result.GetValue(0);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    return answer;
}

__aicore__ inline float RealPower(float base, float exponent, bool integral, int64_t power) {
    if (integral) {
        const uint64_t magnitude = power < 0 ? 0ULL - static_cast<uint64_t>(power) : static_cast<uint64_t>(power);
        return IntegerPower(power < 0 ? 1.0f / base : base, magnitude);
    }
    if (exponent == 0.0f || base == 1.0f) return 1.0f;
    if (base != base || exponent != exponent) return __builtin_nanf("");
    const float absolute = __builtin_fabsf(base);
    if (__builtin_isinf(exponent)) {
        if (absolute == 1.0f) return 1.0f;
        return (absolute > 1.0f) == (exponent > 0.0f) ? __builtin_inff() : 0.0f;
    }
    const bool large = __builtin_fabsf(exponent) >= 16777216.0f;
    const int32_t integer = large ? 0 : static_cast<int32_t>(exponent);
    const bool whole = large || static_cast<float>(integer) == exponent;
    const bool odd = whole && (integer & 1);
    if (base == 0.0f || __builtin_isinf(base)) {
        const float signedBase = odd ? base : absolute;
        return exponent < 0.0f ? 1.0f / signedBase : signedBase;
    }
    if (base < 0.0f && !whole) return __builtin_nanf("");
    if (whole && !large) {
        const uint32_t magnitude = integer < 0 ? static_cast<uint32_t>(-integer) : static_cast<uint32_t>(integer);
        return IntegerPower(integer < 0 ? 1.0f / base : base, magnitude);
    }
    const float result = Evaluate<MathOp::Exp>(exponent * Evaluate<MathOp::Log>(absolute));
    return base < 0.0f && odd ? -result : result;
}

struct ComplexValue {
    float real;
    float imag;
};

__aicore__ inline ComplexValue Multiply(ComplexValue left, ComplexValue right) {
    return {left.real * right.real - left.imag * right.imag,
            left.real * right.imag + left.imag * right.real};
}

__aicore__ inline ComplexValue ComplexPower(ComplexValue base, float real, float imag,
                                            bool integral, int64_t power) {
    if (real == 0.0f && imag == 0.0f) return {1.0f, 0.0f};
    if (integral) {
        uint64_t remaining = power < 0 ? 0ULL - static_cast<uint64_t>(power) : static_cast<uint64_t>(power);
        ComplexValue result{1.0f, 0.0f};
        while (remaining) {
            if (remaining & 1) result = Multiply(result, base);
            remaining >>= 1;
            if (remaining) base = Multiply(base, base);
        }
        if (power >= 0) return result;
        const float norm = result.real * result.real + result.imag * result.imag;
        return {result.real / norm, -result.imag / norm};
    }
    if (base.real == 0.0f && base.imag == 0.0f && imag == 0.0f && real > 0.0f) return {0.0f, 0.0f};
    constexpr float pi = 3.14159265358979323846f;
    const float horizontal = __builtin_fabsf(base.real);
    const float vertical = __builtin_fabsf(base.imag);
    const float largest = horizontal > vertical ? horizontal : vertical;
    const float smallest = horizontal > vertical ? vertical : horizontal;
    const float ratio = __builtin_isinf(smallest) ? 1.0f : smallest / largest;
    const float radius = Evaluate<MathOp::Log>(largest) + 0.5f * Evaluate<MathOp::Log>(1.0f + ratio * ratio);
    float angle = Evaluate<MathOp::Atan>(ratio);
    if (vertical > horizontal) angle = 0.5f * pi - angle;
    if (base.real < 0.0f) angle = pi - angle;
    if (base.imag < 0.0f || (base.imag == 0.0f && 1.0f / base.imag < 0.0f)) angle = -angle;
    const float scale = Evaluate<MathOp::Exp>(real * radius - imag * angle);
    const float phase = imag == 0.0f ? real * angle : real * angle + imag * radius;
    return {scale * Evaluate<MathOp::Cos>(phase), scale * Evaluate<MathOp::Sin>(phase)};
}
}

extern "C" __global__ __aicore__ void pow_generic(
    GM_ADDR input, GM_ADDR output, GM_ADDR extra, int64_t count, int64_t rank,
    int64_t size0, int64_t src0, int64_t dst0, int64_t size1, int64_t src1, int64_t dst1,
    uint32_t type, uint32_t resultType, uint32_t flags, int64_t power, float real, float imag) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t chunk = (count - 1) / cores + 1;
    const int64_t begin = core * chunk;
    const int64_t end = begin + chunk < count ? begin + chunk : count;
    const int64_t local[6] = {size0, src0, dst0, size1, src1, dst1};
    const bool integral = flags & 1;
    const bool negate = flags & 2;
    const bool complexInput = type >= ComplexHalf && type <= ComplexDouble;
    const bool complexOutput = resultType >= ComplexHalf && resultType <= ComplexDouble;
    for (int64_t index = begin; index < end; ++index) {
        int64_t logical = index;
        int64_t source = 0;
        int64_t destination = 0;
        for (int64_t axis = 0; axis < rank; ++axis) {
            const int64_t slot = axis * 3;
            const int64_t size = rank <= 2 ? local[slot] : Read<int64_t>(extra, slot);
            const int64_t src = rank <= 2 ? local[slot + 1] : Read<int64_t>(extra, slot + 1);
            const int64_t dst = rank <= 2 ? local[slot + 2] : Read<int64_t>(extra, slot + 2);
            const int64_t coordinate = logical % size;
            logical /= size;
            source += coordinate * src;
            destination += coordinate * dst;
        }
        if (resultType <= Long || resultType == Bool || resultType >= UInt16) {
            uint64_t value = ReadInteger(input, source, type);
            if (negate) value = 0ULL - value;
            WriteInteger(output, destination, resultType, IntegerPower(value, static_cast<uint64_t>(power)));
        } else if (complexOutput) {
            ComplexValue value{ReadReal(input, complexInput ? source * 2 : source, type),
                               complexInput ? ReadReal(input, source * 2 + 1, type) : 0.0f};
            if (flags & 4) value.imag = -value.imag;
            if (negate) {
                value.real = -value.real;
                value.imag = -value.imag;
            }
            const auto result = ComplexPower(value, real, imag, integral, power);
            WriteReal(output, destination * 2, resultType, result.real);
            WriteReal(output, destination * 2 + 1, resultType, result.imag);
        } else {
            const float value = ReadReal(input, source, type);
            WriteReal(output, destination, resultType, RealPower(negate ? -value : value, real, integral, power));
        }
    }
}
