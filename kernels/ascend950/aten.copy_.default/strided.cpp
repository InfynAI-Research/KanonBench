#include "kernel_operator.h"
#include "types.h"

template <typename Value>
__aicore__ inline uint64_t toUnsignedLong(Value value) {
    return static_cast<uint64_t>(value);
}

__aicore__ inline uint64_t toUnsignedLong(float value) {
    constexpr float boundary = 0x1p63f;
    if (value >= boundary) {
        return static_cast<uint64_t>(static_cast<int64_t>(value - boundary)) + (uint64_t(1) << 63);
    }
    return static_cast<uint64_t>(static_cast<int64_t>(value));
}

template <typename Value>
__aicore__ __attribute__((noinline)) void storeNumber(GM_ADDR address, int32_t kind, Value value) {
    switch (kind) {
        case Byte: *address = static_cast<uint8_t>(value); break;
        case Char: *reinterpret_cast<__gm__ int8_t*>(address) = static_cast<int8_t>(value); break;
        case Short: *reinterpret_cast<__gm__ int16_t*>(address) = static_cast<int16_t>(value); break;
        case Int: *reinterpret_cast<__gm__ int32_t*>(address) = static_cast<int32_t>(value); break;
        case Long: *reinterpret_cast<__gm__ int64_t*>(address) = static_cast<int64_t>(value); break;
        case UShort: *reinterpret_cast<__gm__ uint16_t*>(address) = static_cast<uint16_t>(value); break;
        case UInt: *reinterpret_cast<__gm__ uint32_t*>(address) = static_cast<uint32_t>(value); break;
        case ULong: *reinterpret_cast<__gm__ uint64_t*>(address) = toUnsignedLong(value); break;
        case Bool: *address = static_cast<float>(value) != 0.0f; break;
        case Half: *reinterpret_cast<__gm__ half*>(address) = static_cast<half>(static_cast<float>(value)); break;
        case BFloat: *reinterpret_cast<__gm__ bfloat16_t*>(address) = AscendC::Cast(static_cast<float>(value)); break;
        case Float: *reinterpret_cast<__gm__ float*>(address) = static_cast<float>(value); break;
    }
}

__aicore__ __attribute__((noinline)) void convertNumber(GM_ADDR source, GM_ADDR destination, int32_t srcKind, int32_t dstKind) {
    switch (srcKind) {
        case Bool: storeNumber(destination, dstKind, int32_t(*source != 0)); break;
        case Byte: storeNumber(destination, dstKind, int32_t(*source)); break;
        case Char: storeNumber(destination, dstKind, int32_t(*reinterpret_cast<__gm__ int8_t*>(source))); break;
        case Short: storeNumber(destination, dstKind, int32_t(*reinterpret_cast<__gm__ int16_t*>(source))); break;
        case Int: storeNumber(destination, dstKind, *reinterpret_cast<__gm__ int32_t*>(source)); break;
        case Long: storeNumber(destination, dstKind, *reinterpret_cast<__gm__ int64_t*>(source)); break;
        case UShort: storeNumber(destination, dstKind, int32_t(*reinterpret_cast<__gm__ uint16_t*>(source))); break;
        case UInt: storeNumber(destination, dstKind, *reinterpret_cast<__gm__ uint32_t*>(source)); break;
        case ULong: storeNumber(destination, dstKind, *reinterpret_cast<__gm__ uint64_t*>(source)); break;
        case Half: storeNumber(destination, dstKind, static_cast<float>(*reinterpret_cast<__gm__ half*>(source))); break;
        case BFloat: storeNumber(destination, dstKind, AscendC::Cast(*reinterpret_cast<__gm__ bfloat16_t*>(source))); break;
        case Float: storeNumber(destination, dstKind, *reinterpret_cast<__gm__ float*>(source)); break;
    }
}

extern "C" __global__ __aicore__ void strided_copy(
    GM_ADDR source, GM_ADDR destination, GM_ADDR metadata, int64_t count,
    int32_t rank, int32_t srcKind, int32_t dstKind, int32_t srcBytes, int32_t dstBytes,
    int32_t stage, int64_t size0, int64_t src0, int64_t dst0, int64_t size1, int64_t src1,
    int64_t dst1, int64_t size2, int64_t src2, int64_t dst2, int64_t size3, int64_t src3, int64_t dst3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t local[12] = {size0, src0, dst0, size1, src1, dst1, size2, src2, dst2, size3, src3, dst3};
    auto shape = reinterpret_cast<__gm__ int64_t*>(metadata);
    for (int64_t index = 0; index < count; ++index) {
        int64_t remaining = index;
        int64_t srcOffset = 0;
        int64_t dstOffset = 0;
        for (int32_t axis = 0; axis < rank; ++axis) {
            const int32_t pos = axis * 3;
            const int64_t extent = rank > 4 ? shape[pos] : local[pos];
            const int64_t coord = remaining % extent;
            remaining /= extent;
            srcOffset += coord * (rank > 4 ? shape[pos + 1] : local[pos + 1]);
            dstOffset += coord * (rank > 4 ? shape[pos + 2] : local[pos + 2]);
        }
        GM_ADDR from = source + (stage == 2 ? index : srcOffset) * srcBytes;
        GM_ADDR to = destination + (stage == 1 ? index : dstOffset) * dstBytes;
        if (srcKind == dstKind) {
            for (int32_t part = 0; part < srcBytes; ++part) to[part] = from[part];
        } else {
            const int32_t realSrc = srcKind >= ComplexHalf ? srcKind - ComplexHalf + Half : srcKind;
            const int32_t realDst = dstKind >= ComplexHalf ? dstKind - ComplexHalf + Half : dstKind;
            convertNumber(from, to, realSrc, realDst);
            if (dstKind >= ComplexHalf) {
                if (srcKind >= ComplexHalf) convertNumber(from + srcBytes / 2, to + dstBytes / 2, realSrc, realDst);
                else storeNumber(to + dstBytes / 2, realDst, 0);
            } else if (srcKind >= ComplexHalf && dstKind == Bool && !*to) {
                convertNumber(from + srcBytes / 2, to, realSrc, Bool);
            }
        }
    }
}
