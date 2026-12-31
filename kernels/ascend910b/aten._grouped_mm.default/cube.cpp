#include "kernel_operator.h"

#define KANON_TUNE_TILE_M 128
#define KANON_TUNE_TILE_N 256

using namespace AscendC;

namespace {
constexpr uint32_t BM = KANON_TUNE_TILE_M;
constexpr uint32_t BN = KANON_TUNE_TILE_N;
constexpr uint32_t BK = 64;
constexpr uint32_t PANEL_K = 256;
using Input = bfloat16_t;

class GroupedCube {
    TPipe pipe;
    TQue<TPosition::A1, 2> panelA;
    TQue<TPosition::B1, 2> panelB;
    TQue<TPosition::A2, 2> fragmentA;
    TQue<TPosition::B2, 2> fragmentB;
    TQue<TPosition::CO1, 1> accumulator;
    GlobalTensor<Input> left;
    GlobalTensor<Input> right;
    GlobalTensor<Input> output;
    GlobalTensor<int32_t> ends;
    uint32_t width;
    uint32_t depth;

    __aicore__ inline void Fetch(uint64_t leftBase, uint64_t rightBase,
                                 uint32_t rows, uint32_t cols, uint32_t inner) {
        auto localA = panelA.AllocTensor<Input>();
        auto localB = panelB.AllocTensor<Input>();
        Nd2NzParams copy{};
        copy.ndNum = 1;
        copy.nValue = rows;
        copy.dValue = inner;
        copy.srcDValue = depth;
        copy.dstNzC0Stride = (rows + 15) & ~15U;
        copy.dstNzNStride = 1;
        DataCopy(localA, left[leftBase], copy);
        panelA.EnQue(localA);
        copy.nValue = cols;
        copy.dstNzC0Stride = cols;
        DataCopy(localB, right[rightBase], copy);
        panelB.EnQue(localB);
    }

    __aicore__ inline void Load(const LocalTensor<Input> &localA, const LocalTensor<Input> &localB,
                                uint32_t paddedRows, uint32_t cols, uint32_t kLocal, uint32_t inner) {
        auto tileA = fragmentA.AllocTensor<Input>();
        LoadData2DParams load{};
        load.srcStride = 1;
        load.repeatTimes = paddedRows / 16;
        load.dstGap = inner / 16 - 1;
        load.ifTranspose = false;
        for (uint32_t part = 0; part < inner / 16; ++part) {
            LoadData(tileA[part * 256], localA[(kLocal + part * 16) * paddedRows], load);
        }
        fragmentA.EnQue(tileA);
        auto tileB = fragmentB.AllocTensor<Input>();
        load.repeatTimes = cols * inner / 256;
        load.dstGap = 0;
        LoadData(tileB, localB[kLocal * cols], load);
        fragmentB.EnQue(tileB);
    }

    __aicore__ inline void Tile(uint32_t group, uint32_t row, uint32_t col,
                                uint32_t rows, uint32_t cols) {
        const uint64_t leftBase = static_cast<uint64_t>(row) * depth;
        const uint64_t rightBase = (static_cast<uint64_t>(group) * width + col) * depth;
        const uint32_t paddedRows = (rows + 15) & ~15U;
        Fetch(leftBase, rightBase, rows, cols, depth < PANEL_K ? depth : PANEL_K);
        auto result = accumulator.AllocTensor<float>();
        for (uint32_t start = 0; start < depth; start += PANEL_K) {
            const uint32_t panelDepth = depth - start < PANEL_K ? depth - start : PANEL_K;
            const uint32_t next = start + PANEL_K;
            if (next < depth) {
                Fetch(leftBase + next, rightBase + next, rows, cols,
                      depth - next < PANEL_K ? depth - next : PANEL_K);
            }
            auto localA = panelA.DeQue<Input>();
            auto localB = panelB.DeQue<Input>();
            for (uint32_t kLocal = 0; kLocal < panelDepth; kLocal += BK) {
                const uint32_t inner = panelDepth - kLocal < BK ? panelDepth - kLocal : BK;
                Load(localA, localB, paddedRows, cols, kLocal, inner);
                auto tileA = fragmentA.DeQue<Input>();
                auto tileB = fragmentB.DeQue<Input>();
                MmadParams multiply{};
                multiply.m = paddedRows;
                multiply.n = cols;
                multiply.k = inner;
                multiply.cmatrixInitVal = start == 0 && kLocal == 0;
                Mmad(result, tileA, tileB, multiply);
                if (paddedRows * cols < 10 * 256) {
                    PipeBarrier<PIPE_M>();
                }
                fragmentA.FreeTensor(tileA);
                fragmentB.FreeTensor(tileB);
            }
            panelA.FreeTensor(localA);
            panelB.FreeTensor(localB);
        }
        accumulator.EnQue(result);
        auto completed = accumulator.DeQue<float>();
        FixpipeParamsV220 store{};
        store.nSize = cols;
        store.mSize = rows;
        store.srcStride = paddedRows;
        store.dstStride = width;
        store.ndNum = 1;
        store.quantPre = QuantMode_t::F322BF16;
        Fixpipe(output[static_cast<uint64_t>(row) * width + col], completed, store);
        PipeBarrier<PIPE_ALL>();
        accumulator.FreeTensor(completed);
    }

public:
    __aicore__ inline void Run(GM_ADDR matA, GM_ADDR matB, GM_ADDR offsets, GM_ADDR out,
                               uint32_t groups, uint32_t totalRows, uint32_t cols, uint32_t inner) {
        left.SetGlobalBuffer(reinterpret_cast<__gm__ Input *>(matA));
        right.SetGlobalBuffer(reinterpret_cast<__gm__ Input *>(matB));
        ends.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(offsets));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ Input *>(out));
        width = cols;
        depth = inner;
        pipe.InitBuffer(panelA, 2, BM * PANEL_K * sizeof(Input));
        pipe.InitBuffer(panelB, 2, BN * PANEL_K * sizeof(Input));
        pipe.InitBuffer(fragmentA, 2, BM * BK * sizeof(Input));
        pipe.InitBuffer(fragmentB, 2, BN * BK * sizeof(Input));
        pipe.InitBuffer(accumulator, 1, BM * BN * sizeof(float));
        const uint32_t columnTiles = (width - 1) / BN + 1;
        const uint32_t blocks = GetBlockNum();
        uint64_t ordinal = GetBlockIdx();
        uint64_t prefix = 0;
        uint32_t begin = 0;
        for (uint32_t group = 0; group < groups; ++group) {
            const int32_t rawEnd = ends.GetValue(group);
            const uint32_t end = rawEnd < 0 ? 0 :
                (static_cast<uint32_t>(rawEnd) > totalRows ? totalRows : static_cast<uint32_t>(rawEnd));
            if (end <= begin) {
                continue;
            }
            const uint64_t tileCount = static_cast<uint64_t>((end - begin - 1) / BM + 1) * columnTiles;
            const uint64_t limit = prefix + tileCount;
            for (; ordinal < limit; ordinal += blocks) {
                const uint64_t local = ordinal - prefix;
                const uint32_t row = begin + static_cast<uint32_t>(local / columnTiles) * BM;
                const uint32_t col = static_cast<uint32_t>(local % columnTiles) * BN;
                Tile(group, row, col, end - row < BM ? end - row : BM,
                     width - col < BN ? width - col : BN);
            }
            prefix = limit;
            begin = end;
        }
    }
};
}

extern "C" __global__ __aicore__ void grouped_cube(GM_ADDR matA, GM_ADDR matB,
    GM_ADDR offsets, GM_ADDR out, uint32_t groups, uint32_t rows, uint32_t cols, uint32_t inner) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GroupedCube kernel;
    kernel.Run(matA, matB, offsets, out, groups, rows, cols, inner);
}
