#include "kernel_operator.h"
#include "tiles.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileM = KANON_TUNE_TILE_M;
constexpr uint32_t tileN = KANON_TUNE_TILE_N;
constexpr uint32_t panelK = 16;
constexpr uint32_t leftPanelK = 128;
constexpr uint32_t fractal = 16 * 8;

class NnCube {
    TQue<TPosition::A1, 2> leftL1;
    TQue<TPosition::B1, 2> rightL1;
    TQue<TPosition::A2, 2> leftL0;
    TQue<TPosition::B2, 2> rightL0;
    TQue<TPosition::CO1, 1> resultL0;
    GlobalTensor<float> left, right, output;

    template <uint32_t Rows, uint32_t Cols, class Queue>
    __aicore__ inline void Stage(Queue &queue, const GlobalTensor<float> &source,
                                 uint16_t rows, uint16_t cols, uint16_t pitch) {
        auto panel = queue.template AllocTensor<float>();
        if (rows != Rows || cols != Cols) {
            Fill(panel, InitConstValueParams<float>(1, Rows * Cols / 8, 0, 0.0f));
            PipeBarrier<PIPE_MTE2>();
        }
        Nd2NzParams copy(1, rows, cols, 0, pitch, Rows, 1, 0);
        DataCopy(panel, source, copy);
        queue.EnQue(panel);
    }

    __aicore__ inline void Prepare(const LocalTensor<float> &leftPanel, uint32_t sliceK) {
        auto leftBlock = leftL0.AllocTensor<float>();
        LoadData2DParams loadA(0, panelK / 8, tileM / 16, 0, 0, false, 0);
        for (uint32_t row = 0; row < tileM / 16; ++row) {
            LoadData(leftBlock[row * 16 * panelK], leftPanel[sliceK * tileM + row * fractal], loadA);
        }
        leftL0.EnQue(leftBlock);
        auto rightPanel = rightL1.DeQue<float>();
        auto rightBlock = rightL0.AllocTensor<float>();
        LoadData2dTransposeParams loadB;
        loadB.startIndex = 0;
        loadB.repeatTimes = tileN / 16;
        loadB.srcStride = 1;
        loadB.dstGap = 0;
        loadB.dstFracGap = tileN / 16 - 1;
        LoadDataWithTranspose(rightBlock, rightPanel, loadB);
        rightL0.EnQue(rightBlock);
        rightL1.FreeTensor(rightPanel);
    }

public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR lhs, GM_ADDR rhs, GM_ADDR dst) {
        left.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lhs));
        right.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rhs));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        pipe.InitBuffer(leftL1, 2, tileM * leftPanelK * sizeof(float));
        pipe.InitBuffer(rightL1, 2, tileN * panelK * sizeof(float));
        pipe.InitBuffer(leftL0, 2, tileM * panelK * sizeof(float));
        pipe.InitBuffer(rightL0, 2, tileN * panelK * sizeof(float));
        pipe.InitBuffer(resultL0, 1, tileM * tileN * sizeof(float));
        SetHF32Mode(HF32Mode::DISABLE);
    }

    __aicore__ inline void Tile(int64_t leftBase, int64_t rightBase, int64_t outBase,
                               uint16_t rows, uint16_t cols, int64_t depth,
                               uint16_t rightPitch, uint32_t outPitch) {
        auto accumulator = resultL0.AllocTensor<float>();
        for (int64_t offset = 0; offset < depth; offset += leftPanelK) {
            const uint16_t validK = depth - offset < leftPanelK ? depth - offset : leftPanelK;
            Stage<tileM, leftPanelK>(leftL1, left[leftBase + offset], rows, validK, depth);
            auto leftPanel = leftL1.DeQue<float>();
            for (uint32_t sliceK = 0; sliceK < validK; sliceK += panelK) {
                const int64_t globalK = offset + sliceK;
                const uint16_t valid = validK - sliceK < panelK ? validK - sliceK : panelK;
                Stage<panelK, tileN>(rightL1, right[rightBase + globalK * rightPitch],
                                     valid, cols, rightPitch);
                Prepare(leftPanel, sliceK);
                auto leftBlock = leftL0.DeQue<float>();
                auto rightBlock = rightL0.DeQue<float>();
                MmadParams mad(tileM, tileN, panelK, 0, false, globalK == 0);
                Mmad(accumulator, leftBlock, rightBlock, mad);
                leftL0.FreeTensor(leftBlock);
                rightL0.FreeTensor(rightBlock);
            }
            leftL1.FreeTensor(leftPanel);
        }
        resultL0.EnQue(accumulator);
        auto result = resultL0.DeQue<float>();
        FixpipeParamsV220 store(cols, rows, tileM, outPitch, false);
        Fixpipe<float, float, CFG_ROW_MAJOR>(output[outBase], result, store);
        resultL0.FreeTensor(result);
    }
};
}

extern "C" __global__ __aicore__ void einsum_nn(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR dst, int64_t batches, int64_t channels, int64_t heads,
    int64_t rows, int64_t cols, int64_t depth, int64_t rightBatch, int64_t rightChannel,
    int64_t rightHead, int64_t rightPitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TPipe pipe;
    NnCube cube;
    cube.Init(pipe, lhs, rhs, dst);
    const int64_t rowTiles = (rows + tileM - 1) / tileM;
    const int64_t colTiles = (cols + tileN - 1) / tileN;
    const int64_t count = batches * channels * heads * rowTiles * colTiles;
    for (int64_t index = GetBlockIdx(); index < count; index += GetBlockNum()) {
        const int64_t col = index % colTiles * tileN;
        const int64_t row = index / colTiles % rowTiles * tileM;
        const int64_t matrix = index / colTiles / rowTiles;
        const int64_t head = matrix % heads;
        const int64_t channel = matrix / heads % channels;
        const int64_t batch = matrix / heads / channels;
        const int64_t leftBase = (matrix * rows + row) * depth;
        const int64_t rightBase = batch * rightBatch + channel * rightChannel + head * rightHead + col;
        const int64_t outBase = (matrix * rows + row) * cols + col;
        const uint16_t validRows = rows - row < tileM ? rows - row : tileM;
        const uint16_t validCols = cols - col < tileN ? cols - col : tileN;
        cube.Tile(leftBase, rightBase, outBase, validRows, validCols, depth, rightPitch, cols);
    }
}
