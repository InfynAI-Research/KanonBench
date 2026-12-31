#include "kernel_operator.h"
#include "tiles.h"

using namespace AscendC;

namespace {
constexpr uint32_t PanelK = 64;

__aicore__ inline uint32_t Round16(uint32_t size) {
    return (size + 15) & ~15U;
}

template <bool Transpose>
__aicore__ inline void CopyPanel(LocalTensor<float> panel, GlobalTensor<float> source,
                                 uint32_t outer, uint32_t depth, int64_t pitch) {
    uint32_t rows = Transpose ? depth : outer;
    uint32_t cols = Transpose ? outer : depth;
    Nd2NzParams copy;
    copy.ndNum = 1;
    copy.nValue = rows;
    copy.dValue = cols;
    copy.srcDValue = pitch;
    copy.dstNzC0Stride = Round16(rows);
    copy.dstNzNStride = 1;
    DataCopy(panel, source, copy);
}

template <bool Transpose>
__aicore__ inline void PackPanel(LocalTensor<float> operand, LocalTensor<float> panel,
                                 uint32_t outer, uint32_t depth) {
    LoadData2DParamsV2 load;
    load.mStep = Round16(Transpose ? depth : outer) / 16;
    load.kStep = Transpose ? Round16(outer) / 8 : (depth + 7) / 8;
    load.srcStride = load.mStep;
    load.dstStride = Round16(outer) / 16;
    load.ifTranspose = Transpose;
    LoadData(operand, panel, load);
}

template <uint32_t TileM, uint32_t TileN, bool TransA, bool TransB, bool DoubleBufferC = false>
__aicore__ inline void Gemm(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                            int64_t rows, int64_t cols, int64_t depth, int64_t batches,
                            int64_t batchA, int64_t batchB, int64_t lda, int64_t ldb) {
    TPipe pipe;
    TBuf<TPosition::A1> stageA;
    TBuf<TPosition::B1> stageB;
    TBuf<TPosition::A2> packedA;
    TBuf<TPosition::B2> packedB;
    TBuf<TPosition::CO1> accum;
    constexpr uint32_t panelA = TileM * PanelK;
    constexpr uint32_t panelB = TileN * PanelK;
    constexpr uint32_t tileC = TileM * TileN;
    constexpr uint32_t slotsC = DoubleBufferC ? 2 : 1;
    pipe.InitBuffer(stageA, 2 * panelA * sizeof(float));
    pipe.InitBuffer(stageB, 2 * panelB * sizeof(float));
    pipe.InitBuffer(packedA, 2 * panelA * sizeof(float));
    pipe.InitBuffer(packedB, 2 * panelB * sizeof(float));
    pipe.InitBuffer(accum, slotsC * tileC * sizeof(float));
    auto l1A = stageA.Get<float>();
    auto l1B = stageB.Get<float>();
    auto l0A = packedA.Get<float>();
    auto l0B = packedB.Get<float>();
    auto l0C = accum.Get<float>();
    GlobalTensor<float> gmA, gmB, gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(left));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(right));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    SetHF32Mode(HF32Mode::DISABLE);
    const int64_t tilesN = (cols + TileN - 1) / TileN;
    const int64_t perBatch = ((rows + TileM - 1) / TileM) * tilesN;
    const int64_t total = batches * perBatch;
    const int64_t cores = GetBlockNum();
    const int64_t core = GetBlockIdx();
    int64_t fullEnd = total;
    int64_t workEnd = total;
    if constexpr (DoubleBufferC && !TransB && TileM == 64 && TileN == 64) {
        const int64_t remainder = total % cores;
        if (total >= cores && remainder > 0 && 2 * remainder <= cores &&
            rows % TileM == 0 && cols % TileN == 0) {
            fullEnd = total - remainder;
            workEnd = fullEnd + 2 * remainder;
        }
    }
    TEventID reuse[2];
    for (uint32_t slot = 0; slot < 2; ++slot) {
        reuse[slot] = pipe.AllocEventID<HardEvent::M_MTE1>();
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        SetFlag<HardEvent::M_MTE1>(reuse[slot]);
    }
    SetFlag<HardEvent::FIX_M>(0);
    if constexpr (DoubleBufferC) SetFlag<HardEvent::FIX_M>(1);
    uint32_t outputSlot = 0;
    uint32_t slot = 0;
    for (int64_t work = core; work < workEnd; work += cores) {
        auto accumulator = l0C[outputSlot * tileC];
        const bool split = work >= fullEnd;
        const int64_t original = split ? fullEnd + core / 2 : work;
        const int64_t batch = original / perBatch;
        const int64_t tile = original % perBatch;
        const int64_t row = tile / tilesN * TileM;
        const int64_t col = tile % tilesN * TileN + (split ? (core % 2) * 32 : 0);
        const uint32_t height = rows - row < TileM ? rows - row : TileM;
        const uint32_t width = split ? 32 : (cols - col < TileN ? cols - col : TileN);
        const int64_t baseA = batch * batchA + (TransA ? row : row * lda);
        const int64_t baseB = batch * batchB + (TransB ? col * ldb : col);
        for (int64_t offset = 0; offset < depth; offset += PanelK) {
            const uint32_t count = depth - offset < PanelK ? depth - offset : PanelK;
            auto localA = l1A[slot * panelA];
            auto localB = l1B[slot * panelB];
            auto operandA = l0A[slot * panelA];
            auto operandB = l0B[slot * panelB];
            WaitFlag<HardEvent::MTE1_MTE2>(slot);
            CopyPanel<TransA>(localA, gmA[baseA + (TransA ? offset * lda : offset)], height, count, lda);
            CopyPanel<!TransB>(localB, gmB[baseB + (TransB ? offset : offset * ldb)], width, count, ldb);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
            WaitFlag<HardEvent::MTE2_MTE1>(slot);
            WaitFlag<HardEvent::M_MTE1>(reuse[slot]);
            PackPanel<TransA>(operandA, localA, height, count);
            PackPanel<!TransB>(operandB, localB, width, count);
            SetFlag<HardEvent::MTE1_MTE2>(slot);
            SetFlag<HardEvent::MTE1_M>(slot);
            WaitFlag<HardEvent::MTE1_M>(slot);
            if (offset == 0) WaitFlag<HardEvent::FIX_M>(outputSlot);
            MmadParams multiply;
            multiply.m = height;
            multiply.n = width;
            multiply.k = count;
            multiply.cmatrixInitVal = offset == 0;
            multiply.cmatrixSource = false;
            Mmad(accumulator, operandA, operandB, multiply);
            SetFlag<HardEvent::M_MTE1>(reuse[slot]);
            slot ^= 1;
        }
        SetFlag<HardEvent::M_FIX>(outputSlot);
        WaitFlag<HardEvent::M_FIX>(outputSlot);
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> store(width, height, Round16(height), cols);
        Fixpipe<float, float>(gmC[(batch * rows + row) * cols + col], accumulator, store);
        SetFlag<HardEvent::FIX_M>(outputSlot);
        if constexpr (DoubleBufferC) outputSlot ^= 1;
    }
    WaitFlag<HardEvent::FIX_M>(0);
    if constexpr (DoubleBufferC) WaitFlag<HardEvent::FIX_M>(1);
    for (uint32_t index = 0; index < 2; ++index) {
        WaitFlag<HardEvent::MTE1_MTE2>(index);
        WaitFlag<HardEvent::M_MTE1>(reuse[index]);
        pipe.ReleaseEventID<HardEvent::M_MTE1>(reuse[index]);
    }
}
}

extern "C" __global__ __aicore__ void matmul_cube(
    GM_ADDR left, GM_ADDR right, GM_ADDR output, int64_t rows, int64_t cols, int64_t depth,
    int64_t batches, int64_t batchA, int64_t batchB, int64_t lda, int64_t ldb, uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (mode == 0) {
        Gemm<KANON_TUNE_TILE_M, KANON_TUNE_TILE_N, false, false, true>(
            left, right, output, rows, cols, depth, batches, batchA, batchB, lda, ldb);
    } else if (mode == 1) {
        Gemm<KANON_TUNE_TILE_M, KANON_TUNE_TILE_N, true, false, true>(
            left, right, output, rows, cols, depth, batches, batchA, batchB, lda, ldb);
    } else if (mode == 2) {
        Gemm<64, 64, false, true, true>(left, right, output, rows, cols, depth, batches, batchA, batchB, lda, ldb);
    } else if (mode == 3) {
        Gemm<64, 128, true, false>(left, right, output, rows, cols, depth, batches, batchA, batchB, lda, ldb);
    } else {
        Gemm<64, 128, false, false>(left, right, output, rows, cols, depth, batches, batchA, batchB, lda, ldb);
    }
}
