#include "kernel_operator.h"

using namespace AscendC;

namespace {
template<uint32_t tileS, uint32_t tileH>
class PackSH {
    static constexpr uint32_t elements = tileS * tileH;
    static constexpr uint32_t pitch = tileH + 8;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<QuePosition::VECCALC> indexBuffer;
    GlobalTensor<float> input;
    GlobalTensor<float> packed;

    __aicore__ inline int64_t Stage(int64_t task, int64_t groups, int64_t heads,
                                    int64_t height, int64_t depth, int64_t batchStride,
                                    int64_t groupStride, int64_t rowStride) {
        const int64_t head = task % (heads / tileH) * tileH;
        task /= heads / tileH;
        const int64_t start = task % (depth / tileS) * tileS;
        task /= depth / tileS;
        const int64_t row = task % height;
        const int64_t matrix = task / height;
        const int64_t base = matrix / groups * batchStride + matrix % groups * groupStride +
                             row * rowStride + start * heads + head;
        auto source = inputQueue.AllocTensor<float>();
        DataCopyExtParams load{tileS, tileH * sizeof(float),
                               static_cast<uint32_t>((heads - tileH) * sizeof(float)), 1, 0};
        DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
        DataCopyPad(source, input[base], load, padding);
        inputQueue.EnQue(source);
        return ((matrix * heads + head) * height + row) * depth + start;
    }

public:
    __aicore__ inline void Run(GM_ADDR lhs, GM_ADDR workspace, int64_t batches, int64_t groups,
                               int64_t heads, int64_t height, int64_t depth, int64_t batchStride,
                               int64_t groupStride, int64_t rowStride) {
        input.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lhs));
        packed.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        pipe.InitBuffer(inputQueue, 2, tileS * pitch * sizeof(float));
        pipe.InitBuffer(outputQueue, 2, elements * sizeof(float));
        pipe.InitBuffer(indexBuffer, elements * sizeof(uint32_t));
        auto offsets = indexBuffer.Get<uint32_t>();
        for (uint32_t head = 0; head < tileH; ++head) {
            for (uint32_t inner = 0; inner < tileS; ++inner) {
                offsets.SetValue(head * tileS + inner, (inner * pitch + head) * sizeof(float));
            }
        }
        auto event = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        const int64_t total = batches * groups * height * (depth / tileS) * (heads / tileH);
        const int64_t step = GetBlockNum();
        int64_t task = GetBlockIdx();
        if (task >= total) return;
        int64_t destination = Stage(task, groups, heads, height, depth, batchStride, groupStride, rowStride);
        DataCopyExtParams store{tileH, tileS * sizeof(float), 0,
                                static_cast<uint32_t>((height * depth - tileS) * sizeof(float)), 0};
        for (; task < total; task += step) {
            int64_t nextDestination = 0;
            if (task + step < total) {
                nextDestination = Stage(task + step, groups, heads, height, depth,
                                        batchStride, groupStride, rowStride);
            }
            auto source = inputQueue.DeQue<float>();
            auto transposed = outputQueue.AllocTensor<float>();
            Gather(transposed, source, offsets, 0, elements);
            outputQueue.EnQue(transposed);
            inputQueue.FreeTensor(source);
            auto ready = outputQueue.DeQue<float>();
            DataCopyPad(packed[destination], ready, store);
            outputQueue.FreeTensor(ready);
            destination = nextDestination;
        }
    }
};
}

extern "C" __global__ __aicore__ void einsum_pack(
    GM_ADDR lhs, GM_ADDR workspace, int64_t batches, int64_t groups, int64_t heads,
    int64_t height, int64_t depth, int64_t batchStride, int64_t groupStride, int64_t rowStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (heads % 64 == 0 && depth % 128 == 0) {
        PackSH<128, 64> kernel;
        kernel.Run(lhs, workspace, batches, groups, heads, height, depth, batchStride, groupStride, rowStride);
    } else {
        PackSH<64, 16> kernel;
        kernel.Run(lhs, workspace, batches, groups, heads, height, depth, batchStride, groupStride, rowStride);
    }
}
