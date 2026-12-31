#include "vector_io.h"
#include "mul_types.h"

namespace {
__aicore__ inline float negateValue(float value) {
    return -value;
}

__aicore__ inline float productValue(float left, float right) {
    return left * right;
}

__aicore__ inline float sumValue(float left, float right) {
    return left + right;
}

struct Axis {
    int64_t size;
    int64_t left;
    int64_t right;
};

struct Operand {
    GM_ADDR data;
    int32_t type;
    int32_t flags;

    template <typename Value>
    __aicore__ inline Value read(int64_t index) const {
        return reinterpret_cast<__gm__ Value*>(data)[index];
    }

    __aicore__ inline uint64_t integer(int64_t index) const {
        uint64_t value = 0;
        switch (type) {
            case MulBool: value = read<uint8_t>(index) != 0; break;
            case MulByte: value = read<uint8_t>(index); break;
            case MulChar: value = read<int8_t>(index); break;
            case MulShort: value = read<int16_t>(index); break;
            case MulInt: value = read<int32_t>(index); break;
            case MulU16: value = read<uint16_t>(index); break;
            case MulU32: value = read<uint32_t>(index); break;
            default: value = read<uint64_t>(index); break;
        }
        return (flags & 1) ? uint64_t(0) - value : value;
    }

    template <typename Real>
    __aicore__ inline Real component(int64_t index, bool imaginary) const {
        bool complex = type >= MulComplexHalf && type <= MulComplexDouble;
        if (imaginary && !complex) return Real(0);
        if (complex) index = index * 2 + static_cast<int64_t>(imaginary);
        Real value;
        switch (type) {
            case MulHalf:
            case MulComplexHalf: value = static_cast<float>(read<half>(index)); break;
            case MulBFloat: value = AscendC::Cast(read<bfloat16_t>(index)); break;
            case MulFloat:
            case MulComplexFloat: value = read<float>(index); break;
            case MulU64: return static_cast<Real>(integer(index));
            default: return static_cast<Real>(static_cast<int64_t>(integer(index)));
        }
        if (flags & 1) value = negateValue(value);
        if (imaginary && (flags & 2)) value = negateValue(value);
        return value;
    }
};

template <typename Value>
__aicore__ inline void writeValue(GM_ADDR output, int64_t index, Value value) {
    reinterpret_cast<__gm__ Value*>(output)[index] = value;
}

__aicore__ inline void writeInteger(GM_ADDR output, int64_t index, int32_t type, uint64_t value) {
    switch (type) {
        case MulBool: writeValue<uint8_t>(output, index, value != 0); break;
        case MulByte:
        case MulChar: writeValue<uint8_t>(output, index, value); break;
        case MulShort:
        case MulU16: writeValue<uint16_t>(output, index, value); break;
        case MulInt:
        case MulU32: writeValue<uint32_t>(output, index, value); break;
        default: writeValue<uint64_t>(output, index, value); break;
    }
}

template <typename Real>
__aicore__ inline void multiplyReal(Operand left, Operand right, GM_ADDR output, int32_t type,
    int64_t index, int64_t leftIndex, int64_t rightIndex, bool host, float hostReal, float hostImag) {
    Real lhs = left.component<Real>(leftIndex, false);
    Real rhs = host ? static_cast<Real>(hostReal) : right.component<Real>(rightIndex, false);
    if (type >= MulComplexHalf && type <= MulComplexDouble) {
        Real lhsImag = left.component<Real>(leftIndex, true);
        Real rhsImag = host ? static_cast<Real>(hostImag) : right.component<Real>(rightIndex, true);
        Real real = sumValue(productValue(lhs, rhs), negateValue(productValue(lhsImag, rhsImag)));
        Real imag = sumValue(productValue(lhs, rhsImag), productValue(lhsImag, rhs));
        if (type == MulComplexFloat) {
            writeValue<float>(output, index * 2, real);
            writeValue<float>(output, index * 2 + 1, imag);
        } else {
            writeValue<half>(output, index * 2, static_cast<float>(real));
            writeValue<half>(output, index * 2 + 1, static_cast<float>(imag));
        }
    } else {
        Real value = productValue(lhs, rhs);
        switch (type) {
            case MulFloat: writeValue<float>(output, index, value); break;
            case MulHalf: writeValue<half>(output, index, static_cast<float>(value)); break;
            default: writeValue<bfloat16_t>(output, index, AscendC::Cast(static_cast<float>(value))); break;
        }
    }
}

class BroadcastProduct {
    TPipe pipe;
    TBuf<TPosition::VECCALC> leftBuffer, rightBuffer;

    __aicore__ inline void vectorRun(Operand left, Operand right, GM_ADDR output, int64_t index,
        int64_t lhs, int64_t rhs, uint32_t count, bool scalar, bool host, float factor) {
        auto values = leftBuffer.Get<float>();
        auto factors = rightBuffer.Get<float>();
        loadTile(values, globalView<float>(left.data)[lhs], count);
        if (!scalar) loadTile(factors, globalView<float>(right.data)[rhs], count);
        else if (!host) factor = right.read<float>(rhs);
        synchronizeTile<HardEvent::MTE2_V>();
        if (scalar) Muls(values, values, factor, count);
        else Mul(values, values, factors, count);
        synchronizeTile<HardEvent::V_MTE3>();
        storeTile(globalView<float>(output)[index], values, count);
        synchronizeTile<HardEvent::MTE3_MTE2>();
    }

public:
    __aicore__ inline void run(Operand left, Operand right, GM_ADDR output, GM_ADDR metadata,
        int64_t total, int32_t type, int32_t rank, Axis first, Axis second, Axis third,
        bool host, uint64_t hostInteger, float hostReal, float hostImag) {
        constexpr int64_t tile = 4096;
        auto extra = reinterpret_cast<__gm__ int64_t*>(metadata);
        bool vectorizable = type == MulFloat && left.type == MulFloat && left.flags == 0 &&
            (host || (right.type == MulFloat && right.flags == 0)) && first.left == 1 &&
            (first.right == 0 || first.right == 1) && first.size >= 64;
        if (vectorizable) {
            pipe.InitBuffer(leftBuffer, tile * sizeof(float));
            pipe.InitBuffer(rightBuffer, tile * sizeof(float));
        }
        int64_t block = GetBlockIdx();
        int64_t blocks = GetBlockNum();
        int64_t groups = (total - 1) / 256 + 1;
        int64_t begin = groups * block / blocks * 256;
        int64_t end = groups * (block + 1) / blocks * 256;
        if (end > total) end = total;
        for (int64_t index = begin; index < end;) {
            int64_t remaining = index;
            int64_t lhs = 0;
            int64_t rhs = 0;
            for (int32_t dim = 0; dim < rank; ++dim) {
                Axis axis;
                if (dim == 0) axis = first;
                else if (dim == 1) axis = second;
                else if (dim == 2) axis = third;
                else {
                    int32_t offset = (dim - 3) * 3;
                    axis = Axis{extra[offset], extra[offset + 1], extra[offset + 2]};
                }
                int64_t coordinate = remaining % axis.size;
                remaining /= axis.size;
                lhs += coordinate * axis.left;
                rhs += coordinate * axis.right;
            }
            int64_t length = first.size - index % first.size;
            if (length > end - index) length = end - index;
            if (length > tile) length = tile;
            if (vectorizable) {
                vectorRun(left, right, output, index, lhs, rhs, static_cast<uint32_t>(length),
                          first.right == 0, host, static_cast<float>(hostReal));
            } else {
                for (int64_t lane = 0; lane < length; ++lane) {
                    int64_t leftIndex = lhs + lane * first.left;
                    int64_t rightIndex = rhs + lane * first.right;
                    if (type <= MulLong || type >= MulU16 || type == MulBool) {
                        uint64_t leftValue = left.integer(leftIndex);
                        uint64_t rightValue = host ? hostInteger : right.integer(rightIndex);
                        uint64_t value = type == MulBool ? (leftValue && rightValue) : leftValue * rightValue;
                        writeInteger(output, index + lane, type, value);
                    } else {
                        multiplyReal<float>(left, right, output, type, index + lane, leftIndex, rightIndex,
                                            host, hostReal, hostImag);
                    }
                }
            }
            index += length;
        }
        if (!vectorizable) {
            // Write back scalar stores. DMA-only paths do not need a cache clean.
            GlobalTensor<uint8_t> written;
            written.SetGlobalBuffer(output);
            DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(written);
        }
    }
};
}

extern "C" __global__ __aicore__ void mul_general(GM_ADDR left, GM_ADDR right, GM_ADDR output, GM_ADDR metadata,
    int64_t total, int32_t leftType, int32_t rightType, int32_t outputType, int32_t leftFlags, int32_t rightFlags,
    int32_t rank, int64_t size0, int64_t left0, int64_t right0, int64_t size1, int64_t left1, int64_t right1,
    int64_t size2, int64_t left2, int64_t right2, int32_t host, uint64_t hostInteger, float hostReal, float hostImag) {
    BroadcastProduct kernel;
    kernel.run(Operand{left, leftType, leftFlags}, Operand{right, rightType, rightFlags}, output, metadata,
               total, outputType, rank, Axis{size0, left0, right0}, Axis{size1, left1, right1},
               Axis{size2, left2, right2}, host != 0, hostInteger, hostReal, hostImag);
}

extern "C" __global__ __aicore__ void mul_scalar_i64(GM_ADDR left, GM_ADDR result, int64_t scalar) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 32);
    auto data = buffer.Get<uint64_t>();
    loadTile(data, globalView<uint64_t>(left), 1);
    synchronizeTile<HardEvent::MTE2_S>();
    data.SetValue(0, data.GetValue(0) * static_cast<uint64_t>(scalar));
    synchronizeTile<HardEvent::S_MTE3>();
    storeTile(globalView<uint64_t>(result), data, 1);
}

