#include "kernel_operator.h"

#define KANON_TUNE_TILE_M 256
#define KANON_TUNE_TILE_N 256

using namespace AscendC;

template<int TileM, int TileN, int SlabK = 64>
class GroupedCube {
    static constexpr int PanelK = 64;
    TPipe pipe;
    TQue<TPosition::A1, 2> lhsL1;
    TQue<TPosition::B1, 2> rhsL1;
    TQue<TPosition::A2, 2> lhsL0;
    TQue<TPosition::B2, 2> rhsL0;
    TQue<TPosition::CO1, 1> resultL0;
    GlobalTensor<bfloat16_t> lhs, rhs, output;
    GlobalTensor<int32_t> ends;
    int64_t columns, depth, lhsStride, rhsStride, groupStride;

    __aicore__ inline void Fetch(int64_t row, int64_t col, int64_t group,
                                 int64_t start, uint16_t rows, uint16_t cols,
                                 uint16_t paddedRows, uint16_t slabDepth) {
        auto left = lhsL1.AllocTensor<bfloat16_t>();
        auto right = rhsL1.AllocTensor<bfloat16_t>();
        Nd2NzParams copy;
        copy.ndNum = 1;
        copy.nValue = rows;
        copy.dValue = slabDepth;
        copy.srcDValue = lhsStride;
        copy.dstNzC0Stride = paddedRows;
        copy.dstNzNStride = 1;
        DataCopy(left, lhs[row * lhsStride + start], copy);
        copy.nValue = cols;
        copy.srcDValue = rhsStride;
        copy.dstNzC0Stride = cols;
        DataCopy(right, rhs[group * groupStride + col * rhsStride + start], copy);
        lhsL1.EnQue(left);
        rhsL1.EnQue(right);
    }

    __aicore__ inline void Load(const LocalTensor<bfloat16_t>& left,
                                const LocalTensor<bfloat16_t>& right,
                                uint16_t paddedRows, uint16_t cols,
                                uint16_t offsetK, uint16_t liveK) {
        auto leftCube = lhsL0.AllocTensor<bfloat16_t>();
        auto rightCube = rhsL0.AllocTensor<bfloat16_t>();
        LoadData2DParamsV2 leftParams;
        leftParams.mStep = paddedRows / 16;
        leftParams.kStep = liveK / 16;
        leftParams.srcStride = paddedRows / 16;
        leftParams.dstStride = paddedRows / 16;
        LoadData(leftCube, left[offsetK * paddedRows], leftParams);
        LoadData2DParamsV2 rightParams;
        rightParams.mStep = cols / 16;
        rightParams.kStep = liveK / 16;
        rightParams.srcStride = cols / 16;
        rightParams.dstStride = cols / 16;
        rightParams.ifTranspose = false;
        LoadData(rightCube, right[offsetK * cols], rightParams);
        lhsL0.EnQue(leftCube);
        rhsL0.EnQue(rightCube);
    }

    __aicore__ inline void Compute(int64_t row, int64_t col, int64_t group,
                                   uint16_t rows, uint16_t cols) {
        const uint16_t paddedRows = (rows + 15) & ~15;
        auto accum = resultL0.AllocTensor<float>();
        Fetch(row, col, group, 0, rows, cols, paddedRows,
              depth < SlabK ? depth : SlabK);
        for (int64_t start = 0; start < depth; start += SlabK) {
            const int64_t next = start + SlabK;
            const uint16_t slabDepth = depth - start < SlabK ? depth - start : SlabK;
            if (next < depth) {
                Fetch(row, col, group, next, rows, cols, paddedRows,
                      depth - next < SlabK ? depth - next : SlabK);
            }
            auto leftSlab = lhsL1.DeQue<bfloat16_t>();
            auto rightSlab = rhsL1.DeQue<bfloat16_t>();
            for (uint16_t offsetK = 0; offsetK < SlabK; offsetK += PanelK) {
                if constexpr (SlabK > PanelK) {
                    if (offsetK >= slabDepth) break;
                }
                const uint16_t remaining = slabDepth - offsetK;
                const uint16_t liveK = remaining < PanelK ? remaining : PanelK;
                Load(leftSlab, rightSlab, paddedRows, cols, offsetK, liveK);
                if constexpr (SlabK == PanelK) {
                    lhsL1.FreeTensor(leftSlab);
                    rhsL1.FreeTensor(rightSlab);
                }
                auto left = lhsL0.DeQue<bfloat16_t>();
                auto right = rhsL0.DeQue<bfloat16_t>();
                MmadParams multiply;
                multiply.m = paddedRows;
                multiply.n = cols;
                multiply.k = liveK;
                multiply.cmatrixInitVal = start == 0 && offsetK == 0;
                Mmad(accum, left, right, multiply);
                lhsL0.FreeTensor(left);
                rhsL0.FreeTensor(right);
            }
            if constexpr (SlabK > PanelK) {
                lhsL1.FreeTensor(leftSlab);
                rhsL1.FreeTensor(rightSlab);
            }
        }
        resultL0.EnQue(accum);
        auto result = resultL0.DeQue<float>();
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> store;
        store.mSize = rows;
        store.nSize = cols;
        store.srcStride = paddedRows;
        store.dstStride = columns;
        store.quantPre = QuantMode_t::F322BF16;
        Fixpipe(output[row * columns + col], result, store);
        resultL0.FreeTensor(result);
    }

public:
    __aicore__ inline void Run(GM_ADDR left, GM_ADDR right, GM_ADDR offsets,
                               GM_ADDR out, int64_t totalRows, int64_t totalCols,
                               int64_t totalK, int64_t groups, int64_t leftStride,
                               int64_t rightStride, int64_t batchStride) {
        columns = totalCols;
        depth = totalK;
        lhsStride = leftStride;
        rhsStride = rightStride;
        groupStride = batchStride;
        lhs.SetGlobalBuffer((__gm__ bfloat16_t*)left);
        rhs.SetGlobalBuffer((__gm__ bfloat16_t*)right);
        ends.SetGlobalBuffer((__gm__ int32_t*)offsets);
        output.SetGlobalBuffer((__gm__ bfloat16_t*)out);
        pipe.InitBuffer(lhsL1, 2, TileM * SlabK * sizeof(bfloat16_t));
        pipe.InitBuffer(rhsL1, 2, TileN * SlabK * sizeof(bfloat16_t));
        pipe.InitBuffer(lhsL0, 2, TileM * PanelK * sizeof(bfloat16_t));
        pipe.InitBuffer(rhsL0, 2, TileN * PanelK * sizeof(bfloat16_t));
        pipe.InitBuffer(resultL0, 1, TileM * TileN * sizeof(float));
        const int64_t stripes = (columns + TileN - 1) / TileN;
        int64_t previous = 0;
        int64_t base = 0;
        constexpr bool nFast = TileM == 256 && TileN == 256 && SlabK == 256;
        const int64_t core = GetBlockIdx();
        const int64_t cores = GetBlockNum();
        int64_t wave = 0;
        int64_t finalWave = -1;
        int64_t owner = core;
        int64_t part = 0;
        int64_t parts = 1;
        if constexpr (nFast) {
            if (columns % TileN != 0 && columns % 16 == 0) {
                int64_t totalTiles = 0;
                int64_t startRow = 0;
                for (int64_t group = 0; group < groups; ++group) {
                    const int64_t end = ends.GetValue(group);
                    if (end <= startRow) continue;
                    if (end > totalRows) return;
                    totalTiles += ((end - startRow + TileM - 1) / TileM) * stripes;
                    startRow = end;
                }
                const int64_t remaining = totalTiles % cores;
                if (remaining > 0 && remaining < cores) {
                    finalWave = totalTiles - remaining;
                    owner = core % remaining;
                    part = core / remaining;
                    parts = cores / remaining + (owner < cores % remaining);
                }
            }
        }
        for (int64_t group = 0; group < groups; ++group) {
            const int64_t end = ends.GetValue(group);
            if (end <= previous) continue;
            if (end > totalRows) return;
            const int64_t rowTiles = (end - previous + TileM - 1) / TileM;
            const int64_t limit = base + rowTiles * stripes;
            for (; wave < limit; wave += cores) {
                const bool split = nFast && wave == finalWave;
                const int64_t tile = wave + (split ? owner : core);
                if (tile >= limit) break;
                const int64_t local = tile - base;
                const int64_t rowWindow = local / stripes;
                const int64_t stripe = local % stripes;
                const int64_t serpentineStripe =
                    (rowWindow & 1) ? (stripes - 1 - stripe) : stripe;
                const int64_t row = previous +
                    (nFast ? rowWindow : local % rowTiles) * TileM;
                int64_t col =
                    (nFast ? serpentineStripe : local / rowTiles) * TileN;
                const uint16_t rows = end - row < TileM ? end - row : TileM;
                uint16_t cols = columns - col < TileN ? columns - col : TileN;
                if (split && parts > 1) {
                    const int64_t blocks = cols / 16;
                    const int64_t quotient = blocks / parts;
                    const int64_t remainder = blocks % parts;
                    const int64_t count = quotient + (part < remainder);
                    if (count == 0) continue;
                    col += 16 * (part * quotient + (part < remainder ? part : remainder));
                    cols = 16 * count;
                }
                Compute(row, col, group, rows, cols);
            }
            previous = end;
            base = limit;
        }
    }
};

extern "C" __global__ __aicore__ void grouped_cube(
    GM_ADDR left, GM_ADDR right, GM_ADDR offsets, GM_ADDR out,
    int64_t rows, int64_t cols, int64_t depth, int64_t groups,
    int64_t leftStride, int64_t rightStride, int64_t groupStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (rows <= 32 * groups) {
        GroupedCube<32, 128> engine;
        engine.Run(left, right, offsets, out, rows, cols, depth, groups,
                   leftStride, rightStride, groupStride);
    } else if (rows <= 256 * groups) {
        GroupedCube<256, 128, 256> engine;
        engine.Run(left, right, offsets, out, rows, cols, depth, groups,
                   leftStride, rightStride, groupStride);
    } else {
        GroupedCube<KANON_TUNE_TILE_M, KANON_TUNE_TILE_N, 256> engine;
        engine.Run(left, right, offsets, out, rows, cols, depth, groups,
                   leftStride, rightStride, groupStride);
    }
}
