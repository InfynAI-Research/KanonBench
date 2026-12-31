#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t TileRows = 32;
constexpr int32_t TileK = 512;
constexpr int32_t PanelK = 2048;
constexpr int32_t MaxK = 4096;

static_assert((MaxK + 2 * TileRows * PanelK) * sizeof(bfloat16_t) <= 512 * 1024);
static_assert(2 * TileRows * TileK * sizeof(bfloat16_t) <= 64 * 1024);
class CubeGemv {
    TPipe pipe;
    TQue<TPosition::A1, 1> rhsL1;
    TQue<TPosition::A2, 1> rhsL0;
    TQue<TPosition::B1, 2> matrixL1;
    TQue<TPosition::B2, 1> matrixL0;
    TQue<TPosition::CO1, 1> accumulators;
    GlobalTensor<bfloat16_t> matrix;
    GlobalTensor<bfloat16_t> rhs;
    GlobalTensor<bfloat16_t> output;
    int32_t width;

    __aicore__ inline LocalTensor<bfloat16_t> CacheRhs(int64_t batch) {
        auto staging = rhsL1.AllocTensor<bfloat16_t>();
        DataCopy(staging, rhs[batch * width], static_cast<uint32_t>(width));
        rhsL1.EnQue(staging);
        auto source = rhsL1.DeQue<bfloat16_t>();
        auto cached = rhsL0.AllocTensor<bfloat16_t>();
        LoadData2DParams load;
        load.repeatTimes = static_cast<uint8_t>((width + 255) / 256);
        load.srcStride = 1;
        LoadData(cached, source, load);
        rhsL0.EnQue(cached);
        rhsL1.FreeTensor(source);
        return rhsL0.DeQue<bfloat16_t>();
    }

    __aicore__ inline uint16_t PanelWidth(int32_t start) const {
        return static_cast<uint16_t>(width - start < PanelK ? width - start : PanelK);
    }

    __aicore__ inline void LoadPanel(int64_t base, int32_t start) {
        auto panel = matrixL1.AllocTensor<bfloat16_t>();
        Nd2NzParams pack;
        pack.ndNum = 1;
        pack.nValue = TileRows;
        pack.dValue = PanelWidth(start);
        pack.srcDValue = static_cast<uint16_t>(width);
        pack.dstNzC0Stride = TileRows;
        pack.dstNzNStride = 1;
        DataCopy(panel, matrix[base + start], pack);
        matrixL1.EnQue(panel);
    }

    __aicore__ inline void ComputeTile(int64_t rowBase, const LocalTensor<bfloat16_t>& cached, bool more) {
        const int64_t base = rowBase * width;
        auto result = accumulators.AllocTensor<float>();
        for (int32_t start = 0; start < width; start += PanelK) {
            if (start + PanelK < width) LoadPanel(base, start + PanelK);
            else if (more) LoadPanel(base + TileRows * static_cast<int64_t>(width), 0);
            const int32_t panelWidth = PanelWidth(start);
            auto panel = matrixL1.DeQue<bfloat16_t>();
            for (int32_t localK = 0; localK < panelWidth; localK += TileK) {
                const int32_t globalK = start + localK;
                const int32_t remaining = panelWidth - localK;
                const uint16_t active = static_cast<uint16_t>(remaining < TileK ? remaining : TileK);
                auto packed = matrixL0.AllocTensor<bfloat16_t>();
                LoadData2DParams load;
                load.repeatTimes = static_cast<uint8_t>(TileRows * active / 256);
                load.srcStride = 1;
                load.ifTranspose = false;
                LoadData(packed, panel[localK * TileRows], load);
                matrixL0.EnQue(packed);
                auto ready = matrixL0.DeQue<bfloat16_t>();
                MmadParams multiply;
                multiply.m = 1;
                multiply.n = TileRows;
                multiply.k = active;
                multiply.cmatrixInitVal = globalK == 0;
                Mmad(result, cached[globalK], ready, multiply);
                PipeBarrier<PIPE_M>();
                matrixL0.FreeTensor(ready);
            }
            matrixL1.FreeTensor(panel);
        }
        accumulators.EnQue(result);
        auto ready = accumulators.DeQue<float>();
        FixpipeParamsV220 store(TileRows, 1, 16, TileRows, false);
        store.quantPre = QuantMode_t::F322BF16;
        store.deqScalar = 0;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(output[rowBase], ready, store);
        accumulators.FreeTensor(ready);
    }

public:
    __aicore__ inline void Run(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                               int64_t batches, int64_t rows, int32_t contraction) {
        width = contraction;
        matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(left));
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(right));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(result));
        pipe.InitBuffer(rhsL1, 1, MaxK * sizeof(bfloat16_t));
        pipe.InitBuffer(rhsL0, 1, MaxK * sizeof(bfloat16_t));
        const int32_t panelCapacity = width > TileK ? PanelK : TileK;
        pipe.InitBuffer(matrixL1, 2, TileRows * panelCapacity * sizeof(bfloat16_t));
        pipe.InitBuffer(matrixL0, 2, TileRows * TileK * sizeof(bfloat16_t));
        pipe.InitBuffer(accumulators, 2, 16 * TileRows * sizeof(float));

        const int64_t tilesPerBatch = rows / TileRows;
        const int64_t tiles = batches * tilesPerBatch;
        const int64_t blocks = GetBlockNum();
        const int64_t block = GetBlockIdx();
        const int64_t regular = tiles / blocks;
        const int64_t extra = tiles % blocks;
        const int64_t begin = block * regular + (block < extra ? block : extra);
        const int64_t end = begin + regular + (block < extra ? 1 : 0);
        // Keep one panel in flight across tile and batch boundaries.
        // Each core owns a contiguous range of complete, aligned row tiles.
        if (begin >= end) return;
        LoadPanel(begin * TileRows * width, 0);
        int64_t tile = begin;
        while (tile < end) {
            const int64_t batch = tile / tilesPerBatch;
            const int64_t nextBatch = (batch + 1) * tilesPerBatch;
            const int64_t stop = nextBatch < end ? nextBatch : end;
            auto cached = CacheRhs(batch);
            for (; tile < stop; ++tile) ComputeTile(tile * TileRows, cached, tile + 1 < end);
            rhsL0.FreeTensor(cached);
        }
    }
};
}

extern "C" __global__ __aicore__ void cube_gemv(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                                               int64_t batches, int64_t rows, int32_t contraction) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeGemv kernel;
    kernel.Run(left, right, result, batches, rows, contraction);
}
