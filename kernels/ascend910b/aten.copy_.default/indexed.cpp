#include "kernel_operator.h"

using namespace AscendC;

namespace {
template <typename Value>
__aicore__ inline Value loadValue(GM_ADDR address, int64_t offset) {
    return reinterpret_cast<__gm__ Value*>(address)[offset];
}

template <typename Value>
__aicore__ inline void storeValue(GM_ADDR address, int64_t offset, Value value) {
    reinterpret_cast<__gm__ Value*>(address)[offset] = value;
}

__aicore__ inline void copyBits(GM_ADDR source, GM_ADDR destination,
                                int64_t input, int64_t output, int32_t bytes) {
    switch (bytes) {
        case 1: storeValue(destination, output, loadValue<uint8_t>(source, input)); break;
        case 2: storeValue(destination, output, loadValue<uint16_t>(source, input)); break;
        case 4: storeValue(destination, output, loadValue<uint32_t>(source, input)); break;
        default: {
            // Wide scalar storage, including complex doubles, consists of 64-bit words.
            const int32_t words = bytes / sizeof(uint64_t);
            for (int32_t j = 0; j < words; ++j)
                storeValue(destination, output * words + j, loadValue<uint64_t>(source, input * words + j));
            break;
        }
    }
}

template <typename Number>
__aicore__ inline void writeNumber(GM_ADDR destination, int64_t offset, int32_t type,
                                   Number real, Number imaginary, int32_t flags) {
    if (flags & 2) {
        real = -real;
        imaginary = -imaginary;
    }
    if (flags & 8) imaginary = -imaginary;
    switch (type) {
        case 0: storeValue(destination, offset, static_cast<uint8_t>(static_cast<int32_t>(real))); break;
        case 1: storeValue(destination, offset, static_cast<int8_t>(static_cast<int32_t>(real))); break;
        case 2: storeValue(destination, offset, static_cast<int16_t>(static_cast<int32_t>(real))); break;
        case 3: storeValue(destination, offset, static_cast<int32_t>(real)); break;
        case 4: storeValue(destination, offset, static_cast<int64_t>(real)); break;
        case 5: storeValue(destination, offset, static_cast<half>(static_cast<float>(real))); break;
        case 6: storeValue(destination, offset, static_cast<float>(real)); break;
        case 8: storeValue(destination, offset, static_cast<uint8_t>(real != 0 || imaginary != 0)); break;
        case 9: storeValue(destination, offset, Cast(static_cast<float>(real))); break;
        case 10:
            storeValue(destination, 2 * offset, static_cast<float>(real));
            storeValue(destination, 2 * offset + 1, static_cast<float>(imaginary));
            break;
        case 12:
            storeValue(destination, 2 * offset, static_cast<half>(static_cast<float>(real)));
            storeValue(destination, 2 * offset + 1, static_cast<half>(static_cast<float>(imaginary)));
            break;
    }
}

__aicore__ inline void convertValue(GM_ADDR source, GM_ADDR destination,
                                    int64_t input, int64_t output, int32_t sourceType,
                                    int32_t destinationType, int32_t flags) {
    if (sourceType <= 4 || sourceType == 8) {
        int64_t value = 0;
        switch (sourceType) {
            case 0: value = loadValue<uint8_t>(source, input); break;
            case 1: value = loadValue<int8_t>(source, input); break;
            case 2: value = loadValue<int16_t>(source, input); break;
            case 3: value = loadValue<int32_t>(source, input); break;
            case 4: value = loadValue<int64_t>(source, input); break;
            case 8: value = loadValue<uint8_t>(source, input) != 0; break;
        }
        if (flags & 1) value = -value;
        writeNumber<int64_t>(destination, output, destinationType, value, 0, flags);
        return;
    }
    float real = 0.0f, imaginary = 0.0f;
    switch (sourceType) {
        case 5: real = static_cast<float>(loadValue<half>(source, input)); break;
        case 6: real = loadValue<float>(source, input); break;
        case 9: real = Cast(loadValue<bfloat16_t>(source, input)); break;
        case 10:
            real = loadValue<float>(source, 2 * input);
            imaginary = loadValue<float>(source, 2 * input + 1);
            break;
        case 12:
            real = static_cast<float>(loadValue<half>(source, 2 * input));
            imaginary = static_cast<float>(loadValue<half>(source, 2 * input + 1));
            break;
    }
    if (flags & 1) real = -real;
    if (sourceType >= 10 && ((flags & 1) != ((flags >> 2) & 1))) imaginary = -imaginary;
    writeNumber<float>(destination, output, destinationType, real, imaginary, flags);
}
}

extern "C" __global__ __aicore__ void copy_indexed(
    GM_ADDR source, GM_ADDR destination, GM_ADDR metadata, int64_t count, int64_t rank,
    int32_t sourceType, int32_t destinationType, int32_t flags, int32_t rawBytes,
    int64_t size0, int64_t src0, int64_t dst0, int64_t size1, int64_t src1, int64_t dst1,
    int64_t size2, int64_t src2, int64_t dst2, int64_t size3, int64_t src3, int64_t dst3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t sizes[4] = {size0, size1, size2, size3};
    const int64_t sources[4] = {src0, src1, src2, src3};
    const int64_t destinations[4] = {dst0, dst1, dst2, dst3};
    const int64_t cores = GetBlockNum(), core = GetBlockIdx();
    const int64_t regular = count / cores, extra = count % cores;
    const int64_t begin = regular * core + (core < extra ? core : extra);
    const int64_t end = begin + regular + (core < extra);
    for (int64_t index = begin; index < end; ++index) {
        int64_t remainder = index, input = 0, output = 0;
        for (int64_t axis = 0; axis < rank; ++axis) {
            const int64_t extent = rank <= 4 ? sizes[axis] : loadValue<int64_t>(metadata, 3 * axis);
            const int64_t srcStride = rank <= 4 ? sources[axis] : loadValue<int64_t>(metadata, 3 * axis + 1);
            const int64_t dstStride = rank <= 4 ? destinations[axis] : loadValue<int64_t>(metadata, 3 * axis + 2);
            const int64_t coordinate = remainder % extent;
            remainder /= extent;
            input += coordinate * srcStride;
            output += coordinate * dstStride;
        }
        if (rawBytes) copyBits(source, destination, input, output, rawBytes);
        else convertValue(source, destination, input, output, sourceType, destinationType, flags);
    }
}
