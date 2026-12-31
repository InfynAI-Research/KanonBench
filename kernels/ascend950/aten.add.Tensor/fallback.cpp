#include "kernel_operator.h"

using namespace AscendC;

enum ValueType : int32_t {
    Byte = 0, Char = 1, Short = 2, Int = 3, Long = 4, Half = 5, Float = 6,
    Double = 7, ComplexHalf = 8, ComplexFloat = 9, ComplexDouble = 10,
    Bool = 11, BFloat = 15, UInt16 = 27, UInt32 = 28, UInt64 = 29
};

template <typename Number>
__aicore__ inline Number ReadValue(GM_ADDR data, int64_t offset, int32_t type) {
    switch (type) {
        case Bool:
        case Byte: return reinterpret_cast<__gm__ uint8_t *>(data)[offset];
        case Char: return reinterpret_cast<__gm__ int8_t *>(data)[offset];
        case Short: return reinterpret_cast<__gm__ int16_t *>(data)[offset];
        case Int: return reinterpret_cast<__gm__ int32_t *>(data)[offset];
        case Long: return reinterpret_cast<__gm__ int64_t *>(data)[offset];
        case UInt16: return reinterpret_cast<__gm__ uint16_t *>(data)[offset];
        case UInt32: return reinterpret_cast<__gm__ uint32_t *>(data)[offset];
        case UInt64: return reinterpret_cast<__gm__ uint64_t *>(data)[offset];
        case Half:
            if constexpr (sizeof(Number) == 4) return static_cast<float>(reinterpret_cast<__gm__ half *>(data)[offset]);
            return 0;
        case BFloat: {
            if constexpr (sizeof(Number) == 4) {
                bfloat16_t value = reinterpret_cast<__gm__ bfloat16_t *>(data)[offset];
                return AscendC::Cast(value);
            }
            return 0;
        }
        case Float:
            if constexpr (sizeof(Number) == 4) return reinterpret_cast<__gm__ float *>(data)[offset];
            return 0;
        default: return 0;
    }
}

__aicore__ inline void WriteValue(GM_ADDR data, int64_t offset, int32_t type, uint64_t value) {
    switch (type) {
        case Bool: reinterpret_cast<__gm__ uint8_t *>(data)[offset] = value != 0; break;
        case Byte:
        case Char: reinterpret_cast<__gm__ uint8_t *>(data)[offset] = static_cast<uint8_t>(value); break;
        case Short:
        case UInt16: reinterpret_cast<__gm__ uint16_t *>(data)[offset] = static_cast<uint16_t>(value); break;
        case Int:
        case UInt32: reinterpret_cast<__gm__ uint32_t *>(data)[offset] = static_cast<uint32_t>(value); break;
        case Long:
        case UInt64: reinterpret_cast<__gm__ uint64_t *>(data)[offset] = static_cast<uint64_t>(value); break;
    }
}

__aicore__ inline void WriteValue(GM_ADDR data, int64_t offset, int32_t type, float value) {
    switch (type) {
        case Half: reinterpret_cast<__gm__ half *>(data)[offset] = static_cast<half>(static_cast<float>(value)); break;
        case BFloat: reinterpret_cast<__gm__ bfloat16_t *>(data)[offset] = AscendC::Cast(static_cast<float>(value)); break;
        case Float: reinterpret_cast<__gm__ float *>(data)[offset] = static_cast<float>(value); break;
    }
}

struct Offsets {
    int64_t left, right, output;
};

struct AddLayout {
    __gm__ int64_t *metadata;
    int32_t rank;
    int64_t inner, leftInner, rightInner, outputInner;
    int64_t leftOuter, rightOuter, outputOuter;

    __aicore__ inline Offsets Locate(int64_t index) const {
        int64_t column = index % inner;
        index /= inner;
        Offsets offsets{column * leftInner, column * rightInner, column * outputInner};
        if (rank <= 2) {
            offsets.left += index * leftOuter;
            offsets.right += index * rightOuter;
            offsets.output += index * outputOuter;
        } else {
            for (int32_t axis = rank - 2; axis >= 0; --axis) {
                int64_t extent = metadata[4 * axis];
                int64_t coordinate = index % extent;
                index /= extent;
                offsets.left += coordinate * metadata[4 * axis + 1];
                offsets.right += coordinate * metadata[4 * axis + 2];
                offsets.output += coordinate * metadata[4 * axis + 3];
            }
        }
        return offsets;
    }
};

template <typename Number>
struct Components {
    Number real, imag;
};

template <typename Number>
__aicore__ inline Components<Number> ReadComponents(GM_ADDR data, int64_t offset, int32_t type) {
    if (type >= ComplexHalf && type <= ComplexDouble) {
        return {ReadValue<Number>(data, 2 * offset, type - 3),
                ReadValue<Number>(data, 2 * offset + 1, type - 3)};
    }
    return {ReadValue<Number>(data, offset, type), 0};
}

template <typename Number>
__aicore__ inline void AddComplex(GM_ADDR left, GM_ADDR right, GM_ADDR output, Offsets offsets,
                                   int32_t leftType, int32_t rightType, int32_t resultType,
                                   Number scalarReal, Number scalarImag, Number alphaReal, Number alphaImag,
                                   int32_t flags) {
    auto lhs = ReadComponents<Number>(left, offsets.left, leftType);
    auto rhs = rightType < 0 ? Components<Number>{scalarReal, scalarImag}
                             : ReadComponents<Number>(right, offsets.right, rightType);
    if (flags & 1) lhs.imag = -lhs.imag;
    if (flags & 2) rhs.imag = -rhs.imag;
    if (flags & 4) { lhs.real = -lhs.real; lhs.imag = -lhs.imag; }
    if (flags & 8) { rhs.real = -rhs.real; rhs.imag = -rhs.imag; }
    Number real = lhs.real + (rhs.real * alphaReal - rhs.imag * alphaImag);
    Number imag = lhs.imag + (rhs.imag * alphaReal + rhs.real * alphaImag);
    WriteValue(output, 2 * offsets.output, resultType - 3, real);
    WriteValue(output, 2 * offsets.output + 1, resultType - 3, imag);
}

template <typename Number>
__aicore__ inline void AddReal(GM_ADDR left, GM_ADDR right, GM_ADDR output, Offsets offsets,
                                int32_t leftType, int32_t rightType, int32_t resultType,
                                Number scalar, Number alpha, int32_t flags) {
    Number lhs = ReadValue<Number>(left, offsets.left, leftType);
    Number rhs = rightType < 0 ? scalar : ReadValue<Number>(right, offsets.right, rightType);
    if (flags & 4) lhs = -lhs;
    if (flags & 8) rhs = -rhs;
    if (resultType == Bool) {
        WriteValue(output, offsets.output, Bool, static_cast<uint64_t>(lhs != 0 || (rhs != 0 && alpha != 0)));
    } else {
        WriteValue(output, offsets.output, resultType, lhs + rhs * alpha);
    }
}

extern "C" __global__ __aicore__ void add_strided(
    GM_ADDR left, GM_ADDR right, GM_ADDR output, GM_ADDR metadata, int64_t length,
    int32_t leftType, int32_t rightType, int32_t resultType, int32_t flags, int32_t rank,
    int64_t inner, int64_t leftInner, int64_t rightInner, int64_t outputInner,
    int64_t leftOuter, int64_t rightOuter, int64_t outputOuter,
    float scalarReal, float scalarImag, float alphaReal, float alphaImag,
    int64_t scalarInteger, int64_t alphaInteger) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AddLayout layout{reinterpret_cast<__gm__ int64_t *>(metadata), rank, inner, leftInner, rightInner,
                  outputInner, leftOuter, rightOuter, outputOuter};
    int64_t blocks = GetBlockNum();
    int64_t block = GetBlockIdx();
    int64_t chunk = (length + blocks - 1) / blocks;
    int64_t begin = chunk * block;
    int64_t end = begin + chunk < length ? begin + chunk : length;
    for (int64_t index = begin; index < end;) {
        Offsets offsets = layout.Locate(index);
        int64_t run = inner - index % inner;
        if (run > end - index) run = end - index;
        for (int64_t column = 0; column < run; ++column) {
            if (resultType == ComplexFloat || resultType == ComplexHalf) {
                AddComplex<float>(left, right, output, offsets, leftType, rightType, resultType,
                                  scalarReal, scalarImag, alphaReal, alphaImag, flags);
            } else if (resultType == Float || resultType == Half || resultType == BFloat) {
                AddReal<float>(left, right, output, offsets, leftType, rightType, resultType,
                               scalarReal, alphaReal, flags);
            } else {
                AddReal<uint64_t>(left, right, output, offsets, leftType, rightType, resultType,
                                  scalarInteger, alphaInteger, flags);
            }
            offsets.left += leftInner;
            offsets.right += rightInner;
            offsets.output += outputInner;
        }
        index += run;
    }
}
