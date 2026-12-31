#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileM = 128;
constexpr uint32_t tileN = 64;
constexpr uint32_t panelK = 64;
constexpr uint32_t fragmentK = 32;

class PackedNN {
    TPipe pipe;
    TQue<QuePosition::A1, 2> leftPanel;
    TQue<QuePosition::B1, 2> rightPanel;
    TQue<QuePosition::A2, 2> leftFragment;
    TQue<QuePosition::B2, 2> rightFragment;
    TQue<QuePosition::CO1, 1> accumulator;
    GlobalTensor<float> left;
    GlobalTensor<float> right;
    GlobalTensor<float> output;

    template<uint32_t rows, QuePosition position>
    __aicore__ inline void StageLeft(TQue<position, 2>& queue, GlobalTensor<float>& source,
                                int64_t offset, int64_t pitch) {
        auto panel = queue.template AllocTensor<float>();
        Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = rows;
        params.dValue = panelK;
        params.srcDValue = pitch;
        params.dstNzC0Stride = rows;
        params.dstNzNStride = 1;
        DataCopy(panel, source[offset], params);
        queue.EnQue(panel);
    }

    template<uint32_t rows, QuePosition position>
    __aicore__ inline void LoadLeft(TQue<position, 2>& queue,
                                       const LocalTensor<float>& panel, uint32_t start) {
        auto fragment = queue.template AllocTensor<float>();
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = start / 8;
        params.mStep = rows / 16;
        params.kStep = fragmentK / 8;
        params.srcStride = rows / 16;
        params.dstStride = rows / 16;
        params.ifTranspose = false;
        LoadData(fragment, panel, params);
        queue.EnQue(fragment);
    }

    template<uint32_t columns, QuePosition position>
    __aicore__ inline void Stage(TQue<position, 2>& queue, GlobalTensor<float>& source,
                                int64_t offset, int64_t pitch) {
        auto panel = queue.template AllocTensor<float>();
        Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = panelK;
        params.dValue = columns;
        params.srcDValue = pitch;
        params.dstNzC0Stride = panelK;
        params.dstNzNStride = 1;
        DataCopy(panel, source[offset], params);
        queue.EnQue(panel);
    }

    template<uint32_t columns, QuePosition position>
    __aicore__ inline void LoadFragment(TQue<position, 2>& queue,
                                       const LocalTensor<float>& panel, uint32_t start) {
        auto fragment = queue.template AllocTensor<float>();
        LoadData2DParamsV2 params;
        params.mStep = fragmentK / 16;
        params.kStep = columns / 8;
        params.srcStride = panelK / 16;
        params.dstStride = columns / 16;
        params.ifTranspose = true;
        LoadData(fragment, panel[start * 8], params);
        queue.EnQue(fragment);
    }

    __aicore__ inline void Compute(const LocalTensor<float>& sums, bool first) {
        auto leftNZ = leftPanel.DeQue<float>();
        auto rightNZ = rightPanel.DeQue<float>();
        for (uint32_t start = 0; start < panelK; start += fragmentK) {
            LoadLeft<tileM>(leftFragment, leftNZ, start);
            LoadFragment<tileN>(rightFragment, rightNZ, start);
            auto leftL0 = leftFragment.DeQue<float>();
            auto rightL0 = rightFragment.DeQue<float>();
            MmadParams params;
            params.m = tileM;
            params.n = tileN;
            params.k = fragmentK;
            params.cmatrixInitVal = first && start == 0;
            Mmad(sums, leftL0, rightL0, params);
            leftFragment.FreeTensor(leftL0);
            rightFragment.FreeTensor(rightL0);
        }
        leftPanel.FreeTensor(leftNZ);
        rightPanel.FreeTensor(rightNZ);
    }

public:
    __aicore__ inline void Run(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR result,
                               int64_t batches, int64_t groups, int64_t heads,
                               int64_t height, int64_t width, int64_t depth,
                               int64_t rightBatch, int64_t rightGroup, int64_t rightHead, int64_t rightPitch) {
        left.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lhs));
        right.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rhs));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(result));
        pipe.InitBuffer(leftPanel, 2, panelK * tileM * sizeof(float));
        pipe.InitBuffer(rightPanel, 2, panelK * tileN * sizeof(float));
        pipe.InitBuffer(leftFragment, 2, fragmentK * tileM * sizeof(float));
        pipe.InitBuffer(rightFragment, 2, fragmentK * tileN * sizeof(float));
        pipe.InitBuffer(accumulator, 1, tileM * tileN * sizeof(float));
        SetHF32Mode(HF32Mode::DISABLE);
        const int64_t rowTiles = height / tileM;
        const int64_t columnTiles = width / tileN;
        const int64_t total = batches * groups * heads * rowTiles * columnTiles;
        for (int64_t task = GetBlockIdx(); task < total; task += GetBlockNum()) {
            const int64_t column = task % columnTiles * tileN;
            const int64_t row = task / columnTiles % rowTiles * tileM;
            const int64_t matrix = task / columnTiles / rowTiles;
            const int64_t head = matrix % heads;
            const int64_t group = matrix / heads % groups;
            const int64_t batch = matrix / heads / groups;
            const int64_t leftBase = (matrix * height + row) * depth;
            const int64_t rightBase = batch * rightBatch + group * rightGroup + head * rightHead + column;
            auto sums = accumulator.AllocTensor<float>();
            StageLeft<tileM>(leftPanel, left, leftBase, depth);
            Stage<tileN>(rightPanel, right, rightBase, rightPitch);
            for (int64_t offset = 0; offset < depth; offset += panelK) {
                const int64_t next = offset + panelK;
                if (next < depth) {
                    StageLeft<tileM>(leftPanel, left, leftBase + next, depth);
                    Stage<tileN>(rightPanel, right, rightBase + next * rightPitch, rightPitch);
                }
                Compute(sums, offset == 0);
            }
            accumulator.EnQue(sums);
            auto ready = accumulator.DeQue<float>();
            FixpipeParamsV220 store;
            store.mSize = tileM;
            store.nSize = tileN;
            store.srcStride = tileM;
            store.dstStride = width;
            store.ndNum = 1;
            Fixpipe<float, float, CFG_ROW_MAJOR>(output[(matrix * height + row) * width + column], ready, store);
            accumulator.FreeTensor(ready);
        }
    }
};
}

extern "C" __global__ __aicore__ void einsum_nn(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR result,
    int64_t batches, int64_t groups, int64_t heads, int64_t height, int64_t width, int64_t depth,
    int64_t rightBatch, int64_t rightGroup, int64_t rightHead, int64_t rightPitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    PackedNN kernel;
    kernel.Run(lhs, rhs, result, batches, groups, heads, height, width, depth,
               rightBatch, rightGroup, rightHead, rightPitch);
}
