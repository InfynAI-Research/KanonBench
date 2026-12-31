#include "kernel_operator.h"
#include "matmul_config.h"

using namespace AscendC;

namespace {
template <bool TransA, bool TransB, uint32_t TileRows, uint32_t TileCols>
class CubeContraction {
    TPipe pipe;
    TQue<TPosition::A1, 2> leftL1;
    TQue<TPosition::B1, 2> rightL1;
    TQue<TPosition::A2, 2> leftL0;
    TQue<TPosition::B2, 2> rightL0;
    TQue<TPosition::CO1, 1> resultL0;
    GlobalTensor<float> leftGm, rightGm, outputGm;

    __aicore__ inline void packStrips(LocalTensor<float> dst, GlobalTensor<float> src,
                                      uint32_t height, uint32_t width, uint32_t pitch) {
        Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = 16;
        params.dValue = width;
        params.srcDValue = pitch;
        params.dstNzC0Stride = 16;
        params.dstNzNStride = 1;
        if (height > 0 && height % 16 == 0 &&
            pitch <= 65535u / 16 && width <= 65535u / 16) {
            params.ndNum = height / 16;
            params.srcNdMatrixStride = 16 * pitch;
            params.dstNzMatrixStride = 16 * width;
            DataCopy(dst, src, params);
            return;
        }
        for (uint32_t row = 0; row < height; row += 16) {
            DataCopy(dst[row * width], src[row * pitch], params);
        }
    }

    __aicore__ inline void copyPanelLength(int64_t leftBase, int64_t rightBase,
                                     uint32_t rows, uint32_t cols, uint32_t depth,
                                     uint32_t height, uint32_t width, uint32_t begin, uint32_t length) {
        auto left = leftL1.AllocTensor<float>();
        auto right = rightL1.AllocTensor<float>();
        if constexpr (TransA) {
            packStrips(left, leftGm[leftBase + static_cast<int64_t>(begin) * rows], length, height, rows);
        } else if constexpr (TransB) {
            Nd2NzParams params(1, height, length, 0, depth, height, 1, 0);
            DataCopy(left, leftGm[leftBase + begin], params);
        } else {
            packStrips(left, leftGm[leftBase + begin], height, length, depth);
        }
        leftL1.EnQue(left);
        if constexpr (TransB) {
            Nd2NzParams params(1, width, length, 0, depth, width, 1, 0);
            DataCopy(right, rightGm[rightBase + begin], params);
        } else {
            packStrips(right, rightGm[rightBase + static_cast<int64_t>(begin) * cols], length, width, cols);
        }
        rightL1.EnQue(right);
    }

    __aicore__ inline void copyPanel(int64_t leftBase, int64_t rightBase,
                                     uint32_t rows, uint32_t cols, uint32_t depth,
                                     uint32_t height, uint32_t width, uint32_t begin) {
        const uint32_t length = depth - begin < TILE_K ? depth - begin : TILE_K;
        copyPanelLength(leftBase, rightBase, rows, cols, depth, height, width, begin, length);
    }

    __aicore__ inline void loadLeft(uint32_t height, uint32_t length) {
        auto src = leftL1.DeQue<float>();
        auto dst = leftL0.AllocTensor<float>();
        if constexpr (TransA) {
            LoadData2dTransposeParams params;
            params.repeatTimes = height / 16;
            params.srcStride = 1;
            params.dstGap = length / 8 - 1;
            params.dstFracGap = 0;
            for (uint32_t offset = 0; offset < length; offset += 16) {
                LoadDataWithTranspose(dst[offset * 16], src[offset * height], params);
            }
        } else if constexpr (TransB) {
            LoadData2DParams params;
            params.repeatTimes = length / 8;
            params.srcStride = height / 16;
            for (uint32_t row = 0; row < height; row += 16) {
                LoadData(dst[row * length], src[row * 8], params);
            }
        } else {
            LoadData2DParams params;
            params.repeatTimes = height * length / 128;
            params.srcStride = 1;
            LoadData(dst, src, params);
        }
        leftL0.EnQue(dst);
        leftL1.FreeTensor(src);
    }

    __aicore__ inline void loadRight(uint32_t width, uint32_t length) {
        auto src = rightL1.DeQue<float>();
        auto dst = rightL0.AllocTensor<float>();
        if constexpr (TransB) {
            LoadData2DParams params;
            params.repeatTimes = width * length / 128;
            params.srcStride = 1;
            LoadData(dst, src, params);
        } else {
            LoadData2dTransposeParams params;
            params.repeatTimes = width / 16;
            params.srcStride = 1;
            params.dstGap = 0;
            params.dstFracGap = width / 16 - 1;
            for (uint32_t offset = 0; offset < length; offset += 16) {
                LoadDataWithTranspose(dst[offset * width], src[offset * width], params);
            }
        }
        rightL0.EnQue(dst);
        rightL1.FreeTensor(src);
    }

    __aicore__ inline void initialize(GM_ADDR left, GM_ADDR right, GM_ADDR output) {
        SetHF32Mode(HF32Mode::DISABLE);
        leftGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(left));
        rightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(right));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
        pipe.InitBuffer(leftL1, 2, TileRows * TILE_K * sizeof(float));
        pipe.InitBuffer(rightL1, 2, TileCols * TILE_K * sizeof(float));
        pipe.InitBuffer(leftL0, 2, TileRows * TILE_K * sizeof(float));
        pipe.InitBuffer(rightL0, 2, TileCols * TILE_K * sizeof(float));
        pipe.InitBuffer(resultL0, 1, TileRows * TileCols * sizeof(float));
    }

    template <bool First>
    __aicore__ inline void issuePanel(LocalTensor<float> accumulator, uint32_t rows,
                                      uint32_t cols, uint32_t length) {
        loadLeft(rows, length);
        loadRight(cols, length);
        auto lhs = leftL0.DeQue<float>();
        auto rhs = rightL0.DeQue<float>();
        MmadParams params;
        params.m = rows;
        params.n = cols;
        params.k = length;
        params.cmatrixInitVal = First;
        if constexpr (!First) PipeBarrier<PIPE_M>();
        Mmad(accumulator, lhs, rhs, params);
        leftL0.FreeTensor(lhs);
        rightL0.FreeTensor(rhs);
    }

public:
    template <bool TwoPanels>
    __aicore__ inline void runSingle(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                                     uint32_t rows, uint32_t cols, uint32_t depth,
                                     int64_t leftPitch, int64_t rightPitch, int64_t batches) {
        initialize(left, right, output);
        const int64_t firstBatch = GetBlockIdx();
        const int64_t batchStep = GetBlockNum();
        const int64_t outputPitch = static_cast<int64_t>(rows) * cols;
        const int64_t leftStep = batchStep * leftPitch;
        const int64_t rightStep = batchStep * rightPitch;
        const int64_t outputStep = batchStep * outputPitch;
        int64_t leftBase = firstBatch * leftPitch;
        int64_t rightBase = firstBatch * rightPitch;
        int64_t outputBase = firstBatch * outputPitch;
        const uint32_t firstLength = TwoPanels ? TILE_K : depth;
        FixpipeParamsV220 store(cols, rows, rows, cols, false);
        store.deqScalar = 0;
        for (int64_t batch = firstBatch; batch < batches; batch += batchStep) {
            copyPanelLength(leftBase, rightBase, rows, cols, depth, rows, cols, 0, firstLength);
            auto accumulator = resultL0.AllocTensor<float>();
            if constexpr (TwoPanels) {
                copyPanelLength(leftBase, rightBase, rows, cols, depth, rows, cols, TILE_K, depth - TILE_K);
            }
            issuePanel<true>(accumulator, rows, cols, firstLength);
            if constexpr (TwoPanels) {
                issuePanel<false>(accumulator, rows, cols, depth - TILE_K);
            }
            resultL0.EnQue(accumulator);
            auto result = resultL0.DeQue<float>();
            Fixpipe<float, float, CFG_ROW_MAJOR>(outputGm[outputBase], result, store);
            resultL0.FreeTensor(result);
            leftBase += leftStep;
            rightBase += rightStep;
            outputBase += outputStep;
        }
    }

    __aicore__ inline void run(GM_ADDR left, GM_ADDR right, GM_ADDR output,
                               uint32_t rows, uint32_t cols, uint32_t depth,
                               int64_t leftPitch, int64_t rightPitch, int64_t tiles) {
        initialize(left, right, output);
        const uint32_t rowTiles = (rows + TileRows - 1) / TileRows;
        const uint32_t colTiles = (cols + TileCols - 1) / TileCols;
        for (int64_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            const int64_t batch = tile / (rowTiles * colTiles);
            const uint32_t row = (tile / colTiles % rowTiles) * TileRows;
            const uint32_t col = (tile % colTiles) * TileCols;
            const uint32_t height = rows - row < TileRows ? rows - row : TileRows;
            const uint32_t width = cols - col < TileCols ? cols - col : TileCols;
            const int64_t leftBase = batch * leftPitch + (TransA ? row : row * depth);
            const int64_t rightBase = batch * rightPitch + (TransB ? col * depth : col);
            copyPanel(leftBase, rightBase, rows, cols, depth, height, width, 0);
            auto accumulator = resultL0.AllocTensor<float>();
            for (uint32_t begin = 0; begin < depth; begin += TILE_K) {
                const uint32_t length = depth - begin < TILE_K ? depth - begin : TILE_K;
                if (begin + TILE_K < depth) {
                    copyPanel(leftBase, rightBase, rows, cols, depth, height, width, begin + TILE_K);
                }
                loadLeft(height, length);
                loadRight(width, length);
                auto lhs = leftL0.DeQue<float>();
                auto rhs = rightL0.DeQue<float>();
                MmadParams params;
                params.m = height;
                params.n = width;
                params.k = length;
                params.cmatrixInitVal = begin == 0;
                if (begin != 0) PipeBarrier<PIPE_M>();
                Mmad(accumulator, lhs, rhs, params);
                leftL0.FreeTensor(lhs);
                rightL0.FreeTensor(rhs);
            }
            resultL0.EnQue(accumulator);
            auto result = resultL0.DeQue<float>();
            FixpipeParamsV220 store(width, height, height, cols, false);
            store.deqScalar = 0;
            const int64_t outputOffset = (batch * rows + row) * cols + col;
            Fixpipe<float, float, CFG_ROW_MAJOR>(outputGm[outputOffset], result, store);
            resultL0.FreeTensor(result);
        }
    }
};
}

extern "C" __global__ __aicore__ void matmul_a(GM_ADDR left, GM_ADDR right, GM_ADDR output,
    uint32_t rows, uint32_t cols, uint32_t depth, int64_t leftPitch, int64_t rightPitch, int64_t tiles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeContraction<false, false, TILE_M, TILE_N> kernel;
    kernel.run(left, right, output, rows, cols, depth, leftPitch, rightPitch, tiles);
}

extern "C" __global__ __aicore__ void matmul_at(GM_ADDR left, GM_ADDR right, GM_ADDR output,
    uint32_t rows, uint32_t cols, uint32_t depth, int64_t leftPitch, int64_t rightPitch, int64_t tiles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeContraction<true, false, TILE_M, TILE_N> kernel;
    kernel.run(left, right, output, rows, cols, depth, leftPitch, rightPitch, tiles);
}

extern "C" __global__ __aicore__ void matmul_bt(GM_ADDR left, GM_ADDR right, GM_ADDR output,
    uint32_t rows, uint32_t cols, uint32_t depth, int64_t leftPitch, int64_t rightPitch, int64_t tiles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeContraction<false, true, 64, 64> kernel;
    kernel.run(left, right, output, rows, cols, depth, leftPitch, rightPitch, tiles);
}

extern "C" __global__ __aicore__ void matmul_a_single_k1(GM_ADDR left, GM_ADDR right, GM_ADDR output,
    uint32_t rows, uint32_t cols, uint32_t depth, int64_t leftPitch, int64_t rightPitch, int64_t batches) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeContraction<false, false, TILE_M, TILE_N> kernel;
    kernel.runSingle<false>(left, right, output, rows, cols, depth, leftPitch, rightPitch, batches);
}

extern "C" __global__ __aicore__ void matmul_a_single_k2(GM_ADDR left, GM_ADDR right, GM_ADDR output,
    uint32_t rows, uint32_t cols, uint32_t depth, int64_t leftPitch, int64_t rightPitch, int64_t batches) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeContraction<false, false, TILE_M, TILE_N> kernel;
    kernel.runSingle<true>(left, right, output, rows, cols, depth, leftPitch, rightPitch, batches);
}

extern "C" __global__ __aicore__ void matmul_at_single_k1(GM_ADDR left, GM_ADDR right, GM_ADDR output,
    uint32_t rows, uint32_t cols, uint32_t depth, int64_t leftPitch, int64_t rightPitch, int64_t batches) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeContraction<true, false, TILE_M, TILE_N> kernel;
    kernel.runSingle<false>(left, right, output, rows, cols, depth, leftPitch, rightPitch, batches);
}

extern "C" __global__ __aicore__ void matmul_at_single_k2(GM_ADDR left, GM_ADDR right, GM_ADDR output,
    uint32_t rows, uint32_t cols, uint32_t depth, int64_t leftPitch, int64_t rightPitch, int64_t batches) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeContraction<true, false, TILE_M, TILE_N> kernel;
    kernel.runSingle<true>(left, right, output, rows, cols, depth, leftPitch, rightPitch, batches);
}
