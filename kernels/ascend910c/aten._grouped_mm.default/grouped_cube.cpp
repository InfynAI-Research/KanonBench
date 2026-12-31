#include "kernel_operator.h"

#define KANON_TUNE_TILE_M 128
#define KANON_TUNE_TILE_N 128

using namespace AscendC;

template <uint32_t TM, uint32_t TN, uint32_t TK = 128>
class GroupedCube {
    static constexpr uint32_t Slice = 64;
    static_assert(TK > 0 && TK % Slice == 0,
                  "K panels require complete slices");
    static_assert(2 * (TM + TN) * TK * sizeof(bfloat16_t) <= 524288,
                  "Double-buffered panels exceed L1 capacity");
    static_assert(2 * TM * Slice * sizeof(bfloat16_t) <= 65536,
                  "Left fragments exceed L0A capacity");
    static_assert(TM > 0 && TM % 16 == 0 && TN > 0 && TN % 16 == 0,
                  "Cube tiles require complete BF16 fractals");
    static_assert((Slice / 16) * (TN / 16) <= 255,
                  "Right fragment exceeds LoadData repeat limit");
    static_assert(TM <= 128 && TN <= 256,
                  "Fixpipe store exceeds supported tile dimensions");
    static_assert(2 * TN * Slice * sizeof(bfloat16_t) <= 65536,
                  "Right fragments exceed L0B capacity");
    static_assert(TM * TN * sizeof(float) <= 131072,
                  "Accumulator exceeds L0C capacity");
    TPipe pipe;
    TQue<TPosition::A1, 2> leftPanels;
    TQue<TPosition::B1, 2> rightPanels;
    TQue<TPosition::A2, 2> leftFragments;
    TQue<TPosition::B2, 2> rightFragments;
    TQue<TPosition::CO1, 1> results;
    GlobalTensor<bfloat16_t> left;
    GlobalTensor<bfloat16_t> right;
    GlobalTensor<bfloat16_t> output;
    GlobalTensor<int32_t> endpoints;
    uint32_t depth;
    uint32_t width;

    __aicore__ inline void LoadPanel(int64_t leftBase, int64_t rightBase,
                                     uint32_t offset, uint16_t rows, uint16_t cols,
                                     uint16_t paddedRows) {
        uint16_t count = depth - offset < TK ? depth - offset : TK;
        auto leftPanel = leftPanels.AllocTensor<bfloat16_t>();
        auto rightPanel = rightPanels.AllocTensor<bfloat16_t>();
        if (rows != paddedRows) {
            InitConstValueParams<uint16_t> zero;
            zero.repeatTimes = count / 16;
            zero.blockNum = paddedRows - rows;
            zero.dstGap = rows;
            zero.initValue = 0;
            InitConstValue(leftPanel.template ReinterpretCast<uint16_t>()[rows * 16], zero);
            PipeBarrier<PIPE_MTE2>();
        }
        Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = rows;
        params.dValue = count;
        params.srcNdMatrixStride = 0;
        params.srcDValue = depth;
        params.dstNzC0Stride = paddedRows;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 0;
        DataCopy(leftPanel, left[leftBase + offset], params);
        leftPanels.EnQue(leftPanel);
        if (cols != TN) {
            InitConstValueParams<uint16_t> zero;
            zero.repeatTimes = count / 16;
            zero.blockNum = TN - cols;
            zero.dstGap = cols;
            zero.initValue = 0;
            InitConstValue(rightPanel.template ReinterpretCast<uint16_t>()[cols * 16], zero);
            PipeBarrier<PIPE_MTE2>();
        }
        params.nValue = cols;
        params.dstNzC0Stride = TN;
        DataCopy(rightPanel, right[rightBase + offset], params);
        rightPanels.EnQue(rightPanel);
    }

    __aicore__ inline void Contract(LocalTensor<float> accumulator,
                                    uint32_t panelOffset, uint16_t paddedRows,
                                    uint16_t cols) {
        auto leftPanel = leftPanels.DeQue<bfloat16_t>();
        auto rightPanel = rightPanels.DeQue<bfloat16_t>();
        uint32_t count = depth - panelOffset < TK ? depth - panelOffset : TK;
        for (uint32_t inner = 0; inner < count; inner += Slice) {
            uint16_t active = count - inner < Slice ? count - inner : Slice;
            auto leftFragment = leftFragments.AllocTensor<bfloat16_t>();
            auto rightFragment = rightFragments.AllocTensor<bfloat16_t>();
            LoadData2DParams load;
            load.repeatTimes = active / 16;
            load.srcStride = paddedRows / 16;
            load.ifTranspose = false;
            for (uint32_t row = 0; row < paddedRows; row += 16) {
                LoadData(leftFragment[row * active],
                         leftPanel[inner * paddedRows + row * 16], load);
            }
            leftFragments.EnQue(leftFragment);
            load.repeatTimes = (active / 16) * (cols / 16);
            load.srcStride = 1;
            LoadData(rightFragment, rightPanel[inner * cols], load);
            rightFragments.EnQue(rightFragment);
            auto leftReady = leftFragments.DeQue<bfloat16_t>();
            auto rightReady = rightFragments.DeQue<bfloat16_t>();
            MmadParams multiply;
            multiply.m = paddedRows;
            multiply.n = cols;
            multiply.k = active;
            multiply.cmatrixInitVal = panelOffset == 0 && inner == 0;
            Mmad(accumulator, leftReady, rightReady, multiply);
            leftFragments.FreeTensor(leftReady);
            rightFragments.FreeTensor(rightReady);
        }
        leftPanels.FreeTensor(leftPanel);
        rightPanels.FreeTensor(rightPanel);
    }

    __aicore__ inline void Tile(int64_t group, int64_t row, uint32_t col,
                               uint16_t rows, uint16_t cols) {
        uint16_t paddedRows = (rows + 15) & ~15;
        int64_t leftBase = row * depth;
        int64_t rightBase = (group * width + col) * depth;
        auto accumulator = results.AllocTensor<float>();
        LoadPanel(leftBase, rightBase, 0, rows, cols, paddedRows);
        for (uint32_t offset = 0; offset < depth; offset += TK) {
            if (offset + TK < depth) {
                LoadPanel(leftBase, rightBase, offset + TK, rows, cols, paddedRows);
            }
            Contract(accumulator, offset, paddedRows, TN);
        }
        results.EnQue(accumulator);
        auto ready = results.DeQue<float>();
        FixpipeParamsV220 store;
        store.nSize = cols;
        store.mSize = rows;
        store.srcStride = paddedRows;
        store.dstStride = width;
        store.quantPre = QuantMode_t::F322BF16;
        store.deqScalar = 0;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(output[row * width + col], ready, store);
        results.FreeTensor(ready);
    }

public:
    __aicore__ inline void Run(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR offs, GM_ADDR dst,
                              int64_t groups, uint32_t contraction, uint32_t columns) {
        left.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(lhs));
        right.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rhs));
        endpoints.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(offs));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst));
        depth = contraction;
        width = columns;
        pipe.InitBuffer(leftPanels, 2, TM * TK * sizeof(bfloat16_t));
        pipe.InitBuffer(rightPanels, 2, TN * TK * sizeof(bfloat16_t));
        pipe.InitBuffer(leftFragments, 2, TM * Slice * sizeof(bfloat16_t));
        pipe.InitBuffer(rightFragments, 2, TN * Slice * sizeof(bfloat16_t));
        pipe.InitBuffer(results, 1, TM * TN * sizeof(float));
        int64_t columnTiles = (static_cast<int64_t>(width) + TN - 1) / TN;
        int64_t ordinal = GetBlockIdx();
        int64_t prefix = 0;
        int64_t start = 0;
        for (int64_t group = 0; group < groups; ++group) {
            int64_t end = endpoints.GetValue(group);
            int64_t rows = end - start;
            int64_t rowTiles = (rows + TM - 1) / TM;
            int64_t next = prefix + rowTiles * columnTiles;
            bool rowFastest = TM == 128 && TN == 256 && rowTiles >= 3 &&
                              width % TN == 0 && columnTiles > 0 && 24 % columnTiles == 0;
            for (; ordinal < next; ordinal += 24) {
                int64_t local = ordinal - prefix;
                int64_t row;
                uint32_t col;
                if (rowFastest) {
                    row = start + (local % rowTiles) * TM;
                    col = (local / rowTiles) * TN;
                } else {
                    row = start + (local / columnTiles) * TM;
                    col = (local % columnTiles) * TN;
                }
                uint16_t validRows = end - row < TM ? end - row : TM;
                uint16_t validCols = width - col < TN ? width - col : TN;
                Tile(group, row, col, validRows, validCols);
            }
            start = end;
            prefix = next;
        }
    }
};

extern "C" __global__ __aicore__ void grouped_cube(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR offs, GM_ADDR dst,
    int64_t rows, int64_t groups, uint32_t depth, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (rows < 64 * groups) {
        GroupedCube<32, 128> kernel;
        kernel.Run(lhs, rhs, offs, dst, groups, depth, width);
    } else if ((rows >= 3 * 128 * groups && width >= 256) ||
               (rows >= 128 * groups && width >= 256 && depth >= 2 * 256 && width % 256 == 0)) {
        GroupedCube<128, 256, 256> kernel;
        kernel.Run(lhs, rhs, offs, dst, groups, depth, width);
    } else if (depth >= 2 * 256) {
        GroupedCube<KANON_TUNE_TILE_M, KANON_TUNE_TILE_N, 256> kernel;
        kernel.Run(lhs, rhs, offs, dst, groups, depth, width);
    } else {
        GroupedCube<KANON_TUNE_TILE_M, KANON_TUNE_TILE_N> kernel;
        kernel.Run(lhs, rhs, offs, dst, groups, depth, width);
    }
}
