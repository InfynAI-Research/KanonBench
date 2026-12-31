#include "kernel_operator.h"

using namespace AscendC;

namespace {
template<class Value>
__aicore__ inline Value readValue(GM_ADDR base, int64_t offset) {
    return reinterpret_cast<__gm__ Value*>(base)[offset];
}

template<class Value>
__aicore__ inline void writeValue(GM_ADDR base, int64_t offset, Value value) {
    reinterpret_cast<__gm__ Value*>(base)[offset] = value;
}

__aicore__ inline uint64_t readInteger(GM_ADDR base, int64_t offset, int32_t type) {
    switch (type) {
        case 0: return readValue<uint8_t>(base, offset) != 0;
        case 1: return readValue<uint8_t>(base, offset);
        case 2: return readValue<int8_t>(base, offset);
        case 3: return readValue<int16_t>(base, offset);
        case 4: return readValue<int32_t>(base, offset);
        case 13: return readValue<uint16_t>(base, offset);
        case 14: return readValue<uint32_t>(base, offset);
        default: return readValue<uint64_t>(base, offset);
    }
}

__aicore__ inline void writeInteger(GM_ADDR base, int64_t offset, int32_t type, uint64_t value) {
    switch (type) {
        case 0: writeValue<uint8_t>(base, offset, value != 0); break;
        case 1: case 2: writeValue<uint8_t>(base, offset, value); break;
        case 3: case 13: writeValue<uint16_t>(base, offset, value); break;
        case 4: case 14: writeValue<uint32_t>(base, offset, value); break;
        default: writeValue<uint64_t>(base, offset, value); break;
    }
}

template<class Real>
__aicore__ inline Real readReal(GM_ADDR base, int64_t offset, int32_t type, bool imaginary) {
    switch (type) {
        case 10: return readValue<float>(base, offset * 2 + imaginary);
        case 12: return static_cast<float>(readValue<half>(base, offset * 2 + imaginary));
    }
    if (imaginary) return 0;
    switch (type) {
        case 6: return static_cast<float>(readValue<half>(base, offset));
        case 7: return ToFloat(readValue<bfloat16_t>(base, offset));
        case 8: return readValue<float>(base, offset);
        case 15: {
            const uint64_t value = readValue<uint64_t>(base, offset);
            if (value >> 63)
                return static_cast<float>(static_cast<int64_t>((value >> 1) | (value & 1))) * 2.0f;
            return static_cast<float>(static_cast<int64_t>(value));
        }
        default: return static_cast<int64_t>(readInteger(base, offset, type));
    }
}

template<class Real>
__aicore__ inline void writeReal(GM_ADDR output, int64_t index, int32_t type, Real real, Real imag) {
    switch (type) {
        case 6: writeValue<half>(output, index, static_cast<half>(real)); break;
        case 7: writeValue<bfloat16_t>(output, index, ToBfloat16(static_cast<float>(real))); break;
        case 8: writeValue<float>(output, index, real); break;
        case 10:
            writeValue<float>(output, index * 2, real);
            writeValue<float>(output, index * 2 + 1, imag);
            break;
        case 12:
            writeValue<half>(output, index * 2, static_cast<half>(real));
            writeValue<half>(output, index * 2 + 1, static_cast<half>(imag));
            break;
    }
}

struct Operands {
    GM_ADDR left;
    GM_ADDR right;
    GM_ADDR output;
    int32_t leftType;
    int32_t rightType;
    int32_t outType;
    int64_t integer;
    float real;
    float imag;

    template<class Real>
    __aicore__ inline void floating(int64_t index, int64_t leftOffset, int64_t rightOffset) {
        const Real leftReal = readReal<Real>(left, leftOffset, leftType, false);
        const Real rightReal = rightType < 0 ? static_cast<Real>(real)
                                             : readReal<Real>(right, rightOffset, rightType, false);
        if (outType >= 10 && outType <= 12) {
            const Real leftImag = readReal<Real>(left, leftOffset, leftType, true);
            const Real rightImag = rightType < 0 ? static_cast<Real>(imag)
                                                 : readReal<Real>(right, rightOffset, rightType, true);
            writeReal<Real>(output, index, outType, leftReal * rightReal - leftImag * rightImag,
                            leftReal * rightImag + leftImag * rightReal);
        } else {
            writeReal<Real>(output, index, outType, leftReal * rightReal, 0);
        }
    }

    __aicore__ inline void multiply(int64_t index, int64_t leftOffset, int64_t rightOffset) {
        if (outType <= 5 || outType >= 13) {
            const uint64_t first = readInteger(left, leftOffset, leftType);
            const uint64_t second = rightType < 0 ? static_cast<uint64_t>(integer)
                                                  : readInteger(right, rightOffset, rightType);
            writeInteger(output, index, outType, first * second);
        } else {
            floating<float>(index, leftOffset, rightOffset);
        }
    }
};

class FloatSpans {
    static constexpr uint32_t capacity = 2048;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inputs;
    TQue<TPosition::VECOUT, 1> outputs;
    GlobalTensor<float> left;
    GlobalTensor<float> right;
    GlobalTensor<float> output;

    __aicore__ inline void load(LocalTensor<float> dest, GlobalTensor<float> source, uint32_t count) {
        if ((count & 7) == 0) {
            DataCopy(dest, source, count);
        } else {
            DataCopyExtParams params{1, count * 4, 0, 0, 0};
            DataCopyPadExtParams<float> pad{};
            DataCopyPad(dest, source, params, pad);
        }
    }

public:
    __aicore__ inline void init(const Operands& operands) {
        left.SetGlobalBuffer((__gm__ float*)operands.left);
        right.SetGlobalBuffer((__gm__ float*)operands.right);
        output.SetGlobalBuffer((__gm__ float*)operands.output);
        pipe.InitBuffer(inputs, 1, 2 * capacity * sizeof(float));
        pipe.InitBuffer(outputs, 1, capacity * sizeof(float));
    }

    __aicore__ inline void run(int64_t index, int64_t leftOffset, int64_t rightOffset, int64_t length) {
        for (int64_t start = 0; start < length; start += capacity) {
            const uint32_t count = length - start < capacity ? length - start : capacity;
            auto incoming = inputs.AllocTensor<float>();
            load(incoming, left[leftOffset + start], count);
            load(incoming[capacity], right[rightOffset + start], count);
            inputs.EnQue(incoming);
            auto source = inputs.DeQue<float>();
            auto dest = outputs.AllocTensor<float>();
            Mul(dest, source, source[capacity], count);
            outputs.EnQue(dest);
            inputs.FreeTensor(source);
            auto outgoing = outputs.DeQue<float>();
            if ((count & 7) == 0) {
                DataCopy(output[index + start], outgoing, count);
            } else {
                DataCopyExtParams params{1, count * 4, 0, 0, 0};
                DataCopyPad(output[index + start], outgoing, params);
            }
            outputs.FreeTensor(outgoing);
        }
    }
};
}

extern "C" __global__ __aicore__ void mul_iterator(GM_ADDR left, GM_ADDR right, GM_ADDR output,
    GM_ADDR metadata, int64_t total, int32_t dims, int64_t leftStep, int64_t rightStep,
    int32_t leftType, int32_t rightType, int32_t outType, int64_t integer, float real, float imag) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Operands operands{left, right, output, leftType, rightType, outType, integer, real, imag};
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t chunks = (total + 63) / 64;
    const int64_t begin = chunks * core / cores * 64;
    const int64_t boundary = chunks * (core + 1) / cores * 64;
    const int64_t end = boundary < total ? boundary : total;
    if (begin >= end) return;
    auto meta = reinterpret_cast<__gm__ int64_t*>(metadata);
    const int64_t span = dims > 1 ? meta[0] : total;
    const bool vectorize = leftType == 8 && rightType == 8 && outType == 8 &&
                           leftStep == 1 && rightStep == 1 && span >= 8;
    FloatSpans vectors;
    if (vectorize) vectors.init(operands);
    for (int64_t index = begin; index < end;) {
        const int64_t inner = index % span;
        int64_t outer = index / span;
        int64_t leftOffset = inner * leftStep;
        int64_t rightOffset = inner * rightStep;
        for (int32_t axis = 1; axis < dims; ++axis) {
            const int64_t extent = meta[axis * 3];
            const int64_t coordinate = outer % extent;
            outer /= extent;
            leftOffset += coordinate * meta[axis * 3 + 1];
            rightOffset += coordinate * meta[axis * 3 + 2];
        }
        const int64_t length = span - inner < end - index ? span - inner : end - index;
        if (vectorize) {
            vectors.run(index, leftOffset, rightOffset, length);
        } else {
            for (int64_t lane = 0; lane < length; ++lane) {
                operands.multiply(index + lane, leftOffset + lane * leftStep, rightOffset + lane * rightStep);
            }
        }
        index += length;
    }
}
