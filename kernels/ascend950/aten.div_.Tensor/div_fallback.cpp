#include "kernel_operator.h"
#include "div_types.h"

using namespace AscendC;

namespace {
__aicore__ inline void offsets(const DivLayout& layout, GM_ADDR metadata, int64_t index,
                               int64_t& left, int64_t& right) {
    left = 0;
    right = 0;
    auto extra = reinterpret_cast<__gm__ int64_t*>(metadata);
    for (int32_t axis = 0; axis < layout.rank; ++axis) {
        int32_t base = axis * 3;
        int64_t size = layout.rank <= 4 ? layout.dims[base] : extra[base];
        int64_t lhsStride = layout.rank <= 4 ? layout.dims[base + 1] : extra[base + 1];
        int64_t rhsStride = layout.rank <= 4 ? layout.dims[base + 2] : extra[base + 2];
        int64_t coordinate = index % size;
        index /= size;
        left += coordinate * lhsStride;
        right += coordinate * rhsStride;
    }
}

template<class Real> struct Number { Real real, imag; };

template<class Real, class Storage>
__aicore__ inline Number<Real> readComplex(GM_ADDR source, int64_t index) {
    auto data = reinterpret_cast<__gm__ Storage*>(source) + 2 * index;
    return {static_cast<Real>(data[0]), static_cast<Real>(data[1])};
}

template<class Real>
__aicore__ inline Number<Real> readValue(GM_ADDR source, int64_t index, int32_t type) {
    switch (type) {
        case DivBool:
        case DivU8: return {static_cast<Real>(source[index]), 0};
        case DivI8: return {static_cast<Real>(reinterpret_cast<__gm__ int8_t*>(source)[index]), 0};
        case DivI16: return {static_cast<Real>(reinterpret_cast<__gm__ int16_t*>(source)[index]), 0};
        case DivI32: return {static_cast<Real>(reinterpret_cast<__gm__ int32_t*>(source)[index]), 0};
        case DivI64: return {static_cast<Real>(reinterpret_cast<__gm__ int64_t*>(source)[index]), 0};
        case DivU16: return {static_cast<Real>(reinterpret_cast<__gm__ uint16_t*>(source)[index]), 0};
        case DivU32: return {static_cast<Real>(reinterpret_cast<__gm__ uint32_t*>(source)[index]), 0};
        case DivU64: return {static_cast<Real>(reinterpret_cast<__gm__ uint64_t*>(source)[index]), 0};
        case DivF16: return {static_cast<Real>(reinterpret_cast<__gm__ half*>(source)[index]), 0};
        case DivBF16: {
            bfloat16_t value = reinterpret_cast<__gm__ bfloat16_t*>(source)[index];
            return {static_cast<Real>(ToFloat(value)), 0};
        }
        case DivF32: return {static_cast<Real>(reinterpret_cast<__gm__ float*>(source)[index]), 0};
        case DivC16: return readComplex<Real, half>(source, index);
        case DivC32: return readComplex<Real, float>(source, index);
        default: return {0, 0};
    }
}

template<class Real>
__aicore__ inline Number<Real> transform(Number<Real> value, bool conjugate, bool negative) {
    if (negative) value.real = -value.real;
    if (negative != conjugate) value.imag = -value.imag;
    return value;
}

template<class Real>
__aicore__ inline Number<Real> complexDivide(Number<Real> left, Number<Real> right) {
    Real absReal = right.real < 0 ? -right.real : right.real;
    Real absImag = right.imag < 0 ? -right.imag : right.imag;
    if (absReal == 0 && absImag == 0) {
        return {left.real / right.real, left.imag / right.real};
    }
    if (absReal >= absImag) {
        Real ratio = right.imag / right.real;
        Real scale = right.real + right.imag * ratio;
        return {(left.real + left.imag * ratio) / scale, (left.imag - left.real * ratio) / scale};
    }
    Real ratio = right.real / right.imag;
    Real scale = right.imag + right.real * ratio;
    return {(left.real * ratio + left.imag) / scale, (left.imag * ratio - left.real) / scale};
}

template<class Storage, class Real>
__aicore__ inline void writeComplex(GM_ADDR target, int64_t index, Number<Real> value) {
    auto data = reinterpret_cast<__gm__ Storage*>(target) + 2 * index;
    data[0] = static_cast<Storage>(value.real);
    data[1] = static_cast<Storage>(value.imag);
}

template<class Real>
__aicore__ inline void divide(GM_ADDR self, GM_ADDR other, GM_ADDR metadata, const DivLayout& layout) {
    for (int64_t index = GetBlockIdx(); index < layout.count; index += GetBlockNum()) {
        int64_t lhsOffset, rhsOffset;
        offsets(layout, metadata, index, lhsOffset, rhsOffset);
        if (layout.flags & 16) rhsOffset = index;
        auto left = transform(readValue<Real>(self, lhsOffset, layout.lhsType), layout.flags & 1, layout.flags & 4);
        auto right = transform(readValue<Real>(other, rhsOffset, layout.rhsType), layout.flags & 2, layout.flags & 8);
        if (layout.computeType == DivF16) {
            left.real = static_cast<half>(left.real);
            right.real = static_cast<half>(right.real);
        } else if (layout.computeType == DivBF16) {
            left.real = ToFloat(ToBfloat16(static_cast<float>(left.real)));
            right.real = ToFloat(ToBfloat16(static_cast<float>(right.real)));
        }
        Number<Real> result;
        if (layout.lhsType >= DivC16 && layout.lhsType <= DivC64) {
            result = complexDivide(left, right);
        } else {
            result = {left.real / right.real, 0};
        }
        result = transform(result, layout.flags & 1, layout.flags & 4);
        switch (layout.lhsType) {
            case DivF16: reinterpret_cast<__gm__ half*>(self)[lhsOffset] = static_cast<half>(result.real); break;
            case DivBF16: reinterpret_cast<__gm__ bfloat16_t*>(self)[lhsOffset] = ToBfloat16(static_cast<float>(result.real)); break;
            case DivF32: reinterpret_cast<__gm__ float*>(self)[lhsOffset] = static_cast<float>(result.real); break;
            case DivC16: writeComplex<half>(self, lhsOffset, result); break;
            case DivC32: writeComplex<float>(self, lhsOffset, result); break;
        }
    }
}
}

extern "C" __global__ __aicore__ void div_snapshot(GM_ADDR other, GM_ADDR snapshot, GM_ADDR metadata, DivLayout layout) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    for (int64_t index = GetBlockIdx(); index < layout.count; index += GetBlockNum()) {
        int64_t left, right;
        offsets(layout, metadata, index, left, right);
        for (int32_t byte = 0; byte < layout.rhsBytes; ++byte) {
            snapshot[index * layout.rhsBytes + byte] = other[right * layout.rhsBytes + byte];
        }
    }
}

extern "C" __global__ __aicore__ void div_strided(GM_ADDR self, GM_ADDR other, GM_ADDR metadata, DivLayout layout) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    divide<float>(self, other, metadata, layout);
}
