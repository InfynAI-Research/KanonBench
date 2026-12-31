#include "kernel_operator.h"

using namespace AscendC;

namespace {
using Element = bfloat16_t;
template <bool Gemv>
class PrefillLinear {
    static constexpr int32_t Tile = Gemv ? 128 : 256;
    static constexpr int32_t Fragment = 64;
    static constexpr int32_t PanelRows = Gemv ? 16 : Tile;
    static constexpr int32_t PanelK = Gemv ? 512 : 192;
    static constexpr int32_t CacheK = 6144;
    TQue<QuePosition::A1, 2> inputL1;
    TQue<QuePosition::B1, 2> weightL1;
    TQue<QuePosition::A2, 2> inputL0;
    TQue<QuePosition::B2, 2> weightL0;
    TQue<QuePosition::CO1, 1> resultL0;
    GlobalTensor<Element> input, weight, output;
    int64_t width;
    LocalTensor<Element> cachedInput;

    __aicore__ inline bool CacheInput() const {
        return Gemv && width <= CacheK;
    }

    __aicore__ inline void LoadInput() {
        auto left = inputL1.AllocTensor<Element>();
        InitConstValueParams<uint16_t> zeros(1, PanelRows * CacheK / 16, 0, 0);
        Fill(left.ReinterpretCast<uint16_t>(), zeros);
        PipeBarrier<PIPE_MTE2>();
        Nd2NzParams params(1, 1, width, 0, width, PanelRows, 1, 0);
        DataCopy(left, input, params);
        inputL1.EnQue(left);
        cachedInput = inputL1.DeQue<Element>();
    }

    __aicore__ inline void LoadPanels(int64_t row, int64_t column, int64_t offset,
                                     uint16_t rows, uint16_t columns) {
        auto right = weightL1.AllocTensor<Element>();
        uint32_t count = width - offset < PanelK ? width - offset : PanelK;
        if (!CacheInput()) {
            auto left = inputL1.AllocTensor<Element>();
            if constexpr (Gemv) {
                InitConstValueParams<uint16_t> zeros(1, PanelRows * PanelK / 16, 0, 0);
                Fill(left.ReinterpretCast<uint16_t>(), zeros);
                PipeBarrier<PIPE_MTE2>();
            }
            Nd2NzParams leftParams(1, rows, count, 0, width, PanelRows, 1, 0);
            DataCopy(left, input[row * width + offset], leftParams);
            inputL1.EnQue(left);
        }
        Nd2NzParams params(1, columns, count, 0, width, Tile, 1, 0);
        DataCopy(right, weight[column * width + offset], params);
        weightL1.EnQue(right);
    }

    __aicore__ inline void Multiply(LocalTensor<float> result, int64_t offset,
                                   uint16_t rows, uint16_t columns) {
        auto left = CacheInput() ? cachedInput : inputL1.DeQue<Element>();
        auto right = weightL1.DeQue<Element>();
        uint16_t alignedRows = Gemv ? PanelRows : (rows + 15) / 16 * 16;
        uint16_t count = width - offset < PanelK ? width - offset : PanelK;
        for (uint16_t start = 0; start < count; start += Fragment) {
            uint16_t depth = count - start < Fragment ? count - start : Fragment;
            auto leftFragment = inputL0.AllocTensor<Element>();
            auto rightFragment = weightL0.AllocTensor<Element>();
            uint16_t leftStart = CacheInput() ? (offset + start) / 16 : start / 16;
            LoadData2DParamsV2 leftParams(0, leftStart, alignedRows / 16, depth / 16,
                                          PanelRows / 16, alignedRows / 16, false, 0);
            LoadData(leftFragment, left, leftParams);
            LoadData2DParamsV2 rightParams(0, start / 16, columns / 16, depth / 16,
                                           Tile / 16, columns / 16, false, 0);
            LoadData(rightFragment, right, rightParams);
            inputL0.EnQue(leftFragment);
            weightL0.EnQue(rightFragment);
            auto leftReady = inputL0.DeQue<Element>();
            auto rightReady = weightL0.DeQue<Element>();
            MmadParams params;
            params.m = alignedRows;
            params.n = columns;
            params.k = depth;
            params.cmatrixInitVal = offset == 0 && start == 0;
            Mmad(result, leftReady, rightReady, params);
            inputL0.FreeTensor(leftReady);
            weightL0.FreeTensor(rightReady);
        }
        if (!CacheInput()) {
            inputL1.FreeTensor(left);
        }
        weightL1.FreeTensor(right);
    }

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR inputPtr, GM_ADDR weightPtr, GM_ADDR outputPtr,
                              int64_t rowCount, int64_t columnCount, int64_t contraction) {
        width = contraction;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(inputPtr));
        weight.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(weightPtr));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(outputPtr));
        if (CacheInput()) {
            pipe.InitBuffer(inputL1, 1, PanelRows * CacheK * sizeof(Element));
        } else {
            pipe.InitBuffer(inputL1, 2, PanelRows * PanelK * sizeof(Element));
        }
        pipe.InitBuffer(weightL1, 2, Tile * PanelK * sizeof(Element));
        pipe.InitBuffer(inputL0, 2, PanelRows * Fragment * sizeof(Element));
        pipe.InitBuffer(weightL0, 2, Tile * Fragment * sizeof(Element));
        pipe.InitBuffer(resultL0, 1, PanelRows * Tile * sizeof(float));
        int64_t columnTiles = (columnCount + Tile - 1) / Tile;
        int64_t total = Gemv ? columnTiles : ((rowCount + Tile - 1) / Tile) * columnTiles;
        if (CacheInput()) {
            LoadInput();
        }
        int64_t first = GetBlockIdx();
        int64_t step = GetBlockNum();
        for (int64_t index = first; index < total; index += step) {
            // Schedule nearby M and N tiles together to share the same
            // input and weight working sets across cores. Reverse the
            // column sweep on every other M stripe to retain its edge.
            constexpr int64_t height = 8;
            const int64_t rowTiles = (rowCount + Tile - 1) / Tile;
            const int64_t band = index / (height * columnTiles);
            const int64_t start = band * height;
            const int64_t span = rowTiles-start<height?rowTiles-start:height;
            const int64_t relative = index - start * columnTiles;
            int64_t row = Gemv ? 0 : (start + relative % span) * Tile;
            int64_t tileN = relative / span;
            if ((band & 1) && !Gemv) tileN = columnTiles - 1 - tileN;
            int64_t column = (Gemv ? index : tileN) * Tile;
            uint16_t rows = Gemv ? 1 : (rowCount - row < Tile ? rowCount - row : Tile);
            uint16_t columns = columnCount - column < Tile ? columnCount - column : Tile;
            auto result = resultL0.AllocTensor<float>();
            if (index==first || Gemv) LoadPanels(row, column, 0, rows, columns);
            for (int64_t offset = 0; offset < width; offset += PanelK) {
                if (offset + PanelK < width) {
                    LoadPanels(row, column, offset + PanelK, rows, columns);
                } else if (!Gemv && index+step<total) {
                    constexpr int64_t height = 8;
                    const int64_t rowTiles = (rowCount + Tile - 1) / Tile;
                    const int64_t band = (index+step) / (height * columnTiles);
                    const int64_t start = band * height;
                    const int64_t span = rowTiles-start<height?rowTiles-start:height;
                    const int64_t relative = (index+step) - start * columnTiles;
                    int64_t row = Gemv ? 0 : (start + relative % span) * Tile;
                    int64_t tileN = relative / span;
                    if ((band & 1) && !Gemv) tileN = columnTiles - 1 - tileN;
                    int64_t column = (Gemv ? (index+step) : tileN) * Tile;
                    uint16_t rows = Gemv ? 1 : (rowCount - row < Tile ? rowCount - row : Tile);
                    uint16_t columns = columnCount - column < Tile ? columnCount - column : Tile;
                    LoadPanels(row, column, 0, rows, columns);
                }
                Multiply(result, offset, rows, columns);
            }
            resultL0.EnQue(result);
            auto ready = resultL0.DeQue<float>();
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> params(
                columns, rows, (rows + 15) / 16 * 16, static_cast<uint32_t>(columnCount));
            params.quantPre = QuantMode_t::F322BF16;
            Fixpipe(output[row * columnCount + column], ready, params);
            resultL0.FreeTensor(ready);
        }
        if (CacheInput()) {
            inputL1.FreeTensor(cachedInput);
        }
    }
};
}

extern "C" __global__ __aicore__ void linear_prefill(GM_ADDR input, GM_ADDR weight, GM_ADDR output,
                                                   int64_t rows, int64_t columns, int64_t contraction) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TPipe pipe;
    if (rows == 1) {
        PrefillLinear<true> gemv;
        gemv.Run(pipe, input, weight, output, 1, columns, contraction);
        return;
    }
    PrefillLinear<false> kernel;
    kernel.Run(pipe, input, weight, output, rows, columns, contraction);
}
