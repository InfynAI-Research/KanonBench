#include "kernel_operator.h"
#include "div_types.h"

namespace {
template <typename Real>
struct Number {
    Real real, imag;
};

template <typename Real, typename Storage>
__simt_callee__ inline Real ReadValue(GM_ADDR address, int64_t offset) {
    return static_cast<Real>(reinterpret_cast<__gm__ Storage*>(address)[offset]);
}

template <typename Real>
__simt_callee__ inline Number<Real> ReadNumber(GM_ADDR address, int64_t offset,
                                          int32_t type, int32_t flags) {
    Number<Real> value{0, 0};
    switch (type) {
        case DivBool:
        case DivU8: value.real = ReadValue<Real, uint8_t>(address, offset); break;
        case DivI8: value.real = ReadValue<Real, int8_t>(address, offset); break;
        case DivI16: value.real = ReadValue<Real, int16_t>(address, offset); break;
        case DivI32: value.real = ReadValue<Real, int32_t>(address, offset); break;
        case DivI64: value.real = ReadValue<Real, int64_t>(address, offset); break;
        case DivU16: value.real = ReadValue<Real, uint16_t>(address, offset); break;
        case DivU32: value.real = ReadValue<Real, uint32_t>(address, offset); break;
        case DivU64: value.real = ReadValue<Real, uint64_t>(address, offset); break;
        case DivF16: value.real = ReadValue<float, half>(address, offset); break;
        case DivBF16: value.real = ReadValue<float, bfloat16_t>(address, offset); break;
        case DivF32: value.real = ReadValue<Real, float>(address, offset); break;
        case DivC16:
            value.real = ReadValue<float, half>(address, 2 * offset);
            value.imag = ReadValue<float, half>(address, 2 * offset + 1);
            break;
        case DivC32:
            value.real = ReadValue<Real, float>(address, 2 * offset);
            value.imag = ReadValue<Real, float>(address, 2 * offset + 1);
            break;
    }
    if (flags & 1) value.imag = -value.imag;
    if (flags & 2) {
        value.real = -value.real;
        value.imag = -value.imag;
    }
    return value;
}

template <typename Real>
__simt_callee__ inline Number<Real> ComplexDivide(Number<Real> left, Number<Real> right) {
    Real absReal = __builtin_fabsf(right.real);
    Real absImag = __builtin_fabsf(right.imag);
    Real scale = absReal > absImag ? absReal : absImag;
    if (scale == 0) {
        Real infinity = Real(1) / right.real;
        return {left.real * infinity, left.imag * infinity};
    }
    if (__builtin_isinf(absReal) || __builtin_isinf(absImag)) {
        Real unitReal = __builtin_isinf(absReal) ? (right.real < 0 ? -1.0f : 1.0f) : 0.0f;
        Real unitImag = __builtin_isinf(absImag) ? (right.imag < 0 ? -1.0f : 1.0f) : 0.0f;
        return {Real(0) * (left.real * unitReal + left.imag * unitImag),
                Real(0) * (left.imag * unitReal - left.real * unitImag)};
    }
    Real real = right.real / scale;
    Real imag = right.imag / scale;
    Real norm = real * real + imag * imag;
    Real numeratorReal = left.real / scale;
    Real numeratorImag = left.imag / scale;
    Number<Real> result{(numeratorReal * real + numeratorImag * imag) / norm,
                        (numeratorImag * real - numeratorReal * imag) / norm};
    if (__builtin_isnan(result.real) && __builtin_isnan(result.imag) &&
        (__builtin_isinf(left.real) || __builtin_isinf(left.imag)) &&
        __builtin_isfinite(right.real) && __builtin_isfinite(right.imag)) {
        Real unitReal = __builtin_isinf(left.real) ? (left.real < 0 ? -1.0f : 1.0f) : 0.0f;
        Real unitImag = __builtin_isinf(left.imag) ? (left.imag < 0 ? -1.0f : 1.0f) : 0.0f;
        Real infinity = __builtin_huge_valf();
        return {infinity * (unitReal * real + unitImag * imag),
                infinity * (unitImag * real - unitReal * imag)};
    }
    return result;
}

template <typename Real>
__simt_callee__ inline void WriteNumber(GM_ADDR address, int64_t offset, int32_t type,
                                    Number<Real> value) {
    switch (type) {
        case DivF16:
            reinterpret_cast<__gm__ half*>(address)[offset] = static_cast<half>(static_cast<float>(value.real));
            break;
        case DivBF16:
            reinterpret_cast<__gm__ bfloat16_t*>(address)[offset] = static_cast<bfloat16_t>(static_cast<float>(value.real));
            break;
        case DivF32: reinterpret_cast<__gm__ float*>(address)[offset] = value.real; break;
        case DivC16:
            reinterpret_cast<__gm__ half*>(address)[2 * offset] = static_cast<half>(static_cast<float>(value.real));
            reinterpret_cast<__gm__ half*>(address)[2 * offset + 1] = static_cast<half>(static_cast<float>(value.imag));
            break;
        case DivC32:
            reinterpret_cast<__gm__ float*>(address)[2 * offset] = value.real;
            reinterpret_cast<__gm__ float*>(address)[2 * offset + 1] = value.imag;
            break;
    }
}

constexpr uint32_t threadCount = 128;
__simt_vf__ __launch_bounds__(threadCount) inline void StridedDivide(
    GM_ADDR left, GM_ADDR right, GM_ADDR output, GM_ADDR metadata, DivLayout layout,
    int64_t block, int64_t blocks) {
    using Real = float;
    int64_t chunk = (layout.count - 1) / blocks + 1;
    int64_t begin = block * chunk;
    int64_t end = begin + chunk < layout.count ? begin + chunk : layout.count;
    auto packed = reinterpret_cast<__gm__ int64_t*>(metadata);
    bool complexOutput = layout.outputType >= DivC16 && layout.outputType <= DivC64;
    for (int64_t linear = begin + AscendC::Simt::GetThreadIdx<0>(); linear < end; linear += threadCount) {
        int64_t remaining = linear;
        int64_t leftOffset = 0, rightOffset = 0, outputOffset = 0;
        for (int32_t index = layout.rank - 1; index >= 0; --index) {
            DivAxis axis;
            if (layout.rank <= 4) {
                axis = layout.axes[index];
            } else {
                axis = {packed[4 * index], packed[4 * index + 1],
                        packed[4 * index + 2], packed[4 * index + 3]};
            }
            int64_t coordinate = remaining % axis.size;
            remaining /= axis.size;
            leftOffset += coordinate * axis.left;
            rightOffset += coordinate * axis.right;
            outputOffset += coordinate * axis.output;
        }
        auto numerator = ReadNumber<Real>(left, leftOffset, layout.leftType, layout.leftFlags);
        Number<Real> denominator{static_cast<Real>(layout.scalarReal),
                                 static_cast<Real>(layout.scalarImag)};
        if (layout.rightType >= 0) {
            denominator = ReadNumber<Real>(right, rightOffset, layout.rightType, layout.rightFlags);
        }
        auto quotient = complexOutput ? ComplexDivide(numerator, denominator)
                                      : Number<Real>{numerator.real / denominator.real, 0};
        WriteNumber(output, outputOffset, layout.outputType, quotient);
    }
}
}

extern "C" __global__ __aicore__ void div_strided(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                                                   GM_ADDR metadata, DivLayout layout) {
    AscendC::Simt::VF_CALL<StridedDivide>(AscendC::Simt::Dim3(threadCount), left, right,
        output, metadata, layout, int64_t(AscendC::GetBlockIdx()), int64_t(AscendC::GetBlockNum()));
}
