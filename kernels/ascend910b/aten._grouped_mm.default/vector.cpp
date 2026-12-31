#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t Chunk = 4096;
constexpr int32_t Columns = 64;

class GroupedVector {
    TPipe pipe;
    TQue<TPosition::VECIN, 2> queueA;
    TQue<TPosition::VECIN, 2> queueB;
    TQue<TPosition::VECOUT, 1> queueOut;
    TBuf<TPosition::VECCALC> floatA, floatB, products, scratch, sums;
    GlobalTensor<bfloat16_t> left, right, output;
    GlobalTensor<int32_t> ends;

    __aicore__ inline void Pack(GlobalTensor<bfloat16_t> &source,
                                TQue<TPosition::VECIN, 2> &queue, int64_t base,
                                int64_t stride, int32_t count) {
        auto panel = queue.AllocTensor<bfloat16_t>();
        if (stride == 1) {
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * 2), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad{};
            DataCopyPad(panel, source[base], copy, pad);
        } else {
            auto bits = panel.ReinterpretCast<uint16_t>();
            auto raw = reinterpret_cast<const __gm__ uint16_t *>(source.GetPhyAddr());
            for (int32_t index = 0; index < count; ++index) {
                bits.SetValue(index, raw[base + index * stride]);
            }
            PipeBarrier<PIPE_ALL>();
        }
        queue.EnQue(panel);
    }

    __aicore__ inline float Dot(int64_t baseA, int64_t baseB, int64_t strideA,
                               int64_t strideB, int64_t length) {
        auto valuesA = floatA.Get<float>();
        auto valuesB = floatB.Get<float>();
        auto product = products.Get<float>();
        auto work = scratch.Get<float>();
        float total = 0.0f;
        for (int64_t start = 0; start < length; start += Chunk) {
            const int32_t count = length - start < Chunk ? length - start : Chunk;
            Pack(left, queueA, baseA + start * strideA, strideA, count);
            Pack(right, queueB, baseB + start * strideB, strideB, count);
            auto panelA = queueA.DeQue<bfloat16_t>();
            auto panelB = queueB.DeQue<bfloat16_t>();
            Cast(valuesA, panelA, RoundMode::CAST_NONE, count);
            Cast(valuesB, panelB, RoundMode::CAST_NONE, count);
            queueA.FreeTensor(panelA);
            queueB.FreeTensor(panelB);
            PipeBarrier<PIPE_V>();
            Mul(product, valuesA, valuesB, count);
            PipeBarrier<PIPE_V>();
            const int32_t padded = (count + 63) & ~63;
            if (padded != count) {
                PipeBarrier<PIPE_ALL>();
                for (int32_t index = count; index < padded; ++index) product.SetValue(index, 0.0f);
                PipeBarrier<PIPE_ALL>();
            }
            ReduceSum<float>(valuesA, product, work, padded);
            PipeBarrier<PIPE_ALL>();
            total += valuesA.GetValue(0);
        }
        return total;
    }

public:
    __aicore__ inline void Run(GM_ADDR matA, GM_ADDR matB, GM_ADDR offsets, GM_ADDR out,
        int64_t mode, int64_t groups, int64_t rows, int64_t width, int64_t depth,
        int64_t groupA, int64_t rowA, int64_t innerA, int64_t groupB, int64_t innerB,
        int64_t colB, int64_t offsetStride) {
        left.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(matA));
        right.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(matB));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));
        if (mode != 3) ends.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(offsets));
        pipe.InitBuffer(queueA, 2, Chunk * 2);
        pipe.InitBuffer(queueB, 2, Chunk * 2);
        pipe.InitBuffer(queueOut, 1, Columns * 2);
        pipe.InitBuffer(floatA, Chunk * 4);
        pipe.InitBuffer(floatB, Chunk * 4);
        pipe.InitBuffer(products, Chunk * 4);
        pipe.InitBuffer(scratch, Chunk * 4);
        pipe.InitBuffer(sums, Columns * 4);
        const int64_t colTiles = (width - 1) / Columns + 1;
        const int64_t matrices = mode == 0 || mode == 3 ? groups : 1;
        const int64_t tasks = matrices * rows * colTiles;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t matrix = task / colTiles / rows;
            const int64_t row = task / colTiles % rows;
            const int64_t first = task % colTiles * Columns;
            const int32_t count = width - first < Columns ? width - first : Columns;
            int64_t group = matrix;
            int64_t begin = 0;
            int64_t end = depth;
            if (mode == 0) {
                begin = group == 0 ? 0 : ends.GetValue((group - 1) * offsetStride);
                end = ends.GetValue(group * offsetStride);
            }
            auto values = sums.Get<float>();
            for (int32_t index = 0; index < count; ++index) {
                const int64_t col = first + index;
                if (mode == 1 || mode == 2) {
                    const int64_t coordinate = mode == 1 ? row : col;
                    while (group < groups && ends.GetValue(group * offsetStride) <= coordinate) ++group;
                }
                float value = 0.0f;
                if (group < groups && begin >= 0 && end <= depth && begin < end) {
                    value = Dot(group * groupA + row * rowA + begin * innerA,
                                group * groupB + col * colB + begin * innerB,
                                innerA, innerB, end - begin);
                }
                values.SetValue(index, value);
            }
            PipeBarrier<PIPE_ALL>();
            auto converted = queueOut.AllocTensor<bfloat16_t>();
            Cast(converted, values, RoundMode::CAST_RINT, count);
            queueOut.EnQue(converted);
            auto ready = queueOut.DeQue<bfloat16_t>();
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * 2), 0, 0, 0};
            DataCopyPad(output[(matrix * rows + row) * width + first], ready, copy);
            queueOut.FreeTensor(ready);
            PipeBarrier<PIPE_ALL>();
        }
    }
};
}

extern "C" __global__ __aicore__ void grouped_vector(GM_ADDR matA, GM_ADDR matB,
    GM_ADDR offsets, GM_ADDR out, int64_t mode, int64_t groups, int64_t rows, int64_t width,
    int64_t depth, int64_t groupA, int64_t rowA, int64_t innerA, int64_t groupB,
    int64_t innerB, int64_t colB, int64_t offsetStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GroupedVector kernel;
    kernel.Run(matA, matB, offsets, out, mode, groups, rows, width, depth,
               groupA, rowA, innerA, groupB, innerB, colB, offsetStride);
}
