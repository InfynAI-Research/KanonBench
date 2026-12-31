#include "kernel_operator.h"
#include "matmul_config.h"
#include "binary64.h"

using namespace AscendC;

namespace {
__aicore__ inline void batchOffsets(const MatmulLayout& layout, int64_t batch,
                                    int64_t& leftOffset, int64_t& rightOffset) {
    leftOffset = 0;
    rightOffset = 0;
    for (int axis = static_cast<int>(layout.rank) - 1; axis >= 0; --axis) {
        const int64_t index = batch % layout.sizes[axis];
        batch /= layout.sizes[axis];
        leftOffset += index * layout.leftSteps[axis];
        rightOffset += index * layout.rightSteps[axis];
    }
}

__aicore__ inline float decodeBfloat(uint16_t value) {
    union { uint32_t bits; float number; } repr;
    repr.bits = static_cast<uint32_t>(value) << 16;
    return repr.number;
}

__aicore__ inline uint16_t encodeBfloat(float value) {
    union { uint32_t bits; float number; } repr;
    repr.number = value;
    if ((repr.bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((repr.bits >> 16) | 0x40U);
    }
    const uint32_t bias = 0x7fffU + ((repr.bits >> 16) & 1U);
    return static_cast<uint16_t>((repr.bits + bias) >> 16);
}

template <typename Storage, typename Accumulator, bool Complex = false, bool Bfloat = false>
__aicore__ inline void contract(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                                const MatmulLayout& layout) {
    auto lhs = reinterpret_cast<__gm__ Storage*>(left);
    auto rhs = reinterpret_cast<__gm__ Storage*>(right);
    auto dst = reinterpret_cast<__gm__ Storage*>(output);
    constexpr int components = Complex ? 2 : 1;
    constexpr int chunk = 64 / (components * sizeof(Storage));
    const int64_t elements = layout.batches * layout.rows * layout.cols;
    const bool negate = ((layout.flags >> 2) ^ (layout.flags >> 3)) & 1;
    for (int64_t start = static_cast<int64_t>(GetBlockIdx()) * chunk; start < elements;
         start += static_cast<int64_t>(GetBlockNum()) * chunk) {
        const int64_t finish = start + chunk < elements ? start + chunk : elements;
        for (int64_t index = start; index < finish; ++index) {
            const int64_t rowIndex = index / layout.cols;
            const int64_t col = index % layout.cols;
            const int64_t row = rowIndex % layout.rows;
            int64_t leftBase, rightBase;
            batchOffsets(layout, rowIndex / layout.rows, leftBase, rightBase);
            leftBase += row * layout.leftRow;
            rightBase += col * layout.rightCol;
            Accumulator real = 0;
            Accumulator imag = 0;
            for (int64_t depth = 0; depth < layout.depth; ++depth) {
                const int64_t leftIndex = components * (leftBase + depth * layout.leftDepth);
                const int64_t rightIndex = components * (rightBase + depth * layout.rightDepth);
                Accumulator leftReal, rightReal;
                if constexpr (Bfloat) {
                    leftReal = decodeBfloat(lhs[leftIndex]);
                    rightReal = decodeBfloat(rhs[rightIndex]);
                } else {
                    leftReal = static_cast<Accumulator>(lhs[leftIndex]);
                    rightReal = static_cast<Accumulator>(rhs[rightIndex]);
                }
                if constexpr (Complex) {
                    Accumulator leftImag = static_cast<Accumulator>(lhs[leftIndex + 1]);
                    Accumulator rightImag = static_cast<Accumulator>(rhs[rightIndex + 1]);
                    if (layout.flags & 1) leftImag = -leftImag;
                    if (layout.flags & 2) rightImag = -rightImag;
                    real += leftReal * rightReal - leftImag * rightImag;
                    imag += leftReal * rightImag + leftImag * rightReal;
                } else {
                    real += leftReal * rightReal;
                }
            }
            if constexpr (Bfloat) {
                dst[index] = encodeBfloat(negate ? -real : real);
            } else {
                dst[components * index] = static_cast<Storage>(negate ? -real : real);
            }
            if constexpr (Complex) {
                dst[components * index + 1] = static_cast<Storage>(negate ? -imag : imag);
            }
        }
    }
}

class VectorContraction {
    static constexpr uint32_t width = 64;
    static constexpr uint32_t panel = 64;
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputQueue;
    TQue<TPosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> productBuffer;
    GlobalTensor<float> rightGm;
    GlobalTensor<float> outputGm;

public:
    __aicore__ inline void run(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                               const MatmulLayout& layout) {
        auto lhs = reinterpret_cast<__gm__ float*>(left);
        rightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(right));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
        pipe.InitBuffer(inputQueue, 2, panel * width * sizeof(float));
        pipe.InitBuffer(outputQueue, 1, width * sizeof(float));
        pipe.InitBuffer(productBuffer, width * sizeof(float));
        auto product = productBuffer.Get<float>();
        const int64_t groups = (layout.cols + width - 1) / width;
        const int64_t jobs = layout.batches * layout.rows * groups;
        for (int64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
            const int64_t rowIndex = job / groups;
            const int64_t col = (job % groups) * width;
            const uint32_t count = layout.cols - col < width ? layout.cols - col : width;
            int64_t leftBase, rightBase;
            batchOffsets(layout, rowIndex / layout.rows, leftBase, rightBase);
            leftBase += (rowIndex % layout.rows) * layout.leftRow;
            rightBase += col;
            auto accumulator = outputQueue.AllocTensor<float>();
            Duplicate(accumulator, 0.0f, width);
            PipeBarrier<PIPE_V>();
            for (int64_t begin = 0; begin < layout.depth; begin += panel) {
                const uint16_t length = layout.depth - begin < panel ? layout.depth - begin : panel;
                auto input = inputQueue.AllocTensor<float>();
                DataCopyExtParams copy{};
                copy.blockCount = length;
                copy.blockLen = count * sizeof(float);
                copy.srcStride = (layout.rightDepth - count) * sizeof(float);
                copy.dstStride = (width - ((count + 7) / 8) * 8) / 8;
                DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
                DataCopyPad(input, rightGm[rightBase + begin * layout.rightDepth], copy, padding);
                inputQueue.EnQue(input);
                auto values = inputQueue.DeQue<float>();
                for (uint32_t offset = 0; offset < length; ++offset) {
                    const float factor = lhs[leftBase + (begin + offset) * layout.leftDepth];
                    Muls(product, values[offset * width], factor, count);
                    PipeBarrier<PIPE_V>();
                    Add(accumulator, accumulator, product, count);
                    PipeBarrier<PIPE_V>();
                }
                inputQueue.FreeTensor(values);
            }
            outputQueue.EnQue(accumulator);
            auto result = outputQueue.DeQue<float>();
            DataCopyExtParams store{};
            store.blockCount = 1;
            store.blockLen = count * sizeof(float);
            DataCopyPad(outputGm[rowIndex * layout.cols + col], result, store);
            outputQueue.FreeTensor(result);
        }
    }
};
}

extern "C" __global__ __aicore__ void matmul_general(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                                                    MatmulLayout layout) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (layout.dtype == MM_FLOAT && layout.flags == 0 && layout.rightCol == 1 &&
        layout.rightDepth >= layout.cols && layout.rightDepth <= 1073741823 && layout.cols >= 8) {
        VectorContraction kernel;
        kernel.run(left, right, output, layout);
        return;
    }
    switch (layout.dtype) {
        case MM_FLOAT: contract<float, float>(left, right, output, layout); break;
        case MM_HALF: contract<half, float>(left, right, output, layout); break;
        case MM_BFLOAT: contract<uint16_t, float, false, true>(left, right, output, layout); break;
        case MM_DOUBLE: contract<uint64_t, Binary64>(left, right, output, layout); break;
        case MM_COMPLEX: contract<float, float, true>(left, right, output, layout); break;
        case MM_COMPLEX_DOUBLE: contract<uint64_t, Binary64, true>(left, right, output, layout); break;
        case MM_COMPLEX_HALF: contract<half, float, true>(left, right, output, layout); break;
        case MM_BYTE: contract<uint8_t, uint32_t>(left, right, output, layout); break;
        case MM_CHAR: contract<int8_t, uint32_t>(left, right, output, layout); break;
        case MM_SHORT: contract<int16_t, uint32_t>(left, right, output, layout); break;
        case MM_INT: contract<int32_t, uint32_t>(left, right, output, layout); break;
        case MM_LONG: contract<int64_t, uint64_t>(left, right, output, layout); break;
    }
}

// The empty sum has the all-zero representation in every admitted storage
// type, including both components of a complex number. No inputs are read.
extern "C" __global__ __aicore__ void matmul_empty_sum(GM_ADDR output, uint64_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tileBytes = 16 * 1024;
    if (!bytes) return;
    const uint64_t tiles = (bytes - 1) / tileBytes + 1;
    LocalTensor<float> zero(TPosition::VECOUT, 0, tileBytes / sizeof(float));
    Duplicate<float>(zero, 0.0f, static_cast<int32_t>(tileBytes / sizeof(float)));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    auto source = zero.ReinterpretCast<uint8_t>();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint64_t step = GetBlockNum();
    for (uint64_t tile = GetBlockIdx(); tile < tiles; tile += step) {
        const uint64_t offset = tile * tileBytes;
        const uint64_t remaining = bytes - offset;
        const uint32_t length = remaining < tileBytes ? static_cast<uint32_t>(remaining) : tileBytes;
        GlobalTensor<uint8_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output) + offset, length);
        const DataCopyExtParams exact{1, length, 0, 0, 0};
        DataCopyPad(target, source, exact);
    }
}
