#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int64_t rows = 64;
constexpr int64_t columns = 128;
constexpr int64_t maxStride = 1LL << 40;

__aicore__ inline void TransposeTile(const LocalTensor<uint16_t>& dst,
                                     const LocalTensor<uint16_t>& src) {
    LocalTensor<uint16_t> sources[16], targets[16];
    const TransDataTo5HDParams params{false, false, 8, 1, 64};
    for (int group = 0; group < 64; group += 16) {
        #pragma unroll
        for (int lane = 0; lane < 16; ++lane) {
            sources[lane] = src[lane * rows + group];
            targets[lane] = dst[(group + lane) * columns];
        }
        TransDataTo5HD<uint16_t>(targets, sources, params);
    }
}

__aicore__ inline void LoadTile(const LocalTensor<uint16_t>& tile,
                               const GlobalTensor<uint16_t>& input,
                               int64_t base, int64_t sequence,
                               uint16_t height, uint16_t width) {
    const int64_t gap = (sequence - height) * 2;
    const int64_t localGap = 4 - (height + 15) / 16;
    DataCopyPadExtParams<uint16_t> padding{false, 0, 0, 0};
    if (gap < maxStride) {
        DataCopyExtParams params{width, uint32_t(height) * 2, gap, localGap, 0};
        DataCopyPad(tile, input[base], params, padding);
    } else {
        DataCopyExtParams params{1, uint32_t(height) * 2, 0, 0, 0};
        for (int feature = 0; feature < width; ++feature) {
            DataCopyPad(tile[feature * rows], input[base + feature * sequence], params, padding);
        }
    }
}

__aicore__ inline void StoreTile(GlobalTensor<uint16_t>& output,
                                const LocalTensor<uint16_t>& tile,
                                int64_t base, int64_t pitch, int64_t features,
                                int64_t repeats, uint16_t height, uint16_t width) {
    const int64_t gap = (pitch - width) * 2;
    const int64_t localGap = 8 - (width + 15) / 16;
    for (int64_t copy = 0; copy < repeats; ++copy) {
        const int64_t start = base + copy * features;
        if (gap < maxStride) {
            DataCopyExtParams params{height, uint32_t(width) * 2, localGap, gap, 0};
            DataCopyPad(output[start], tile, params);
        } else {
            DataCopyExtParams params{1, uint32_t(width) * 2, 0, 0, 0};
            for (int row = 0; row < height; ++row) {
                DataCopyPad(output[start + row * pitch], tile[row * columns], params);
            }
        }
    }
}
}

extern "C" __global__ __aicore__ void repeat_stream(
    GM_ADDR source, GM_ADDR destination, int64_t batches, int64_t sequence,
    int64_t axis, int64_t features, int64_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputs;
    TQue<TPosition::VECOUT, 2> outputs;
    pipe.InitBuffer(inputs, 2, rows * columns * 2);
    pipe.InitBuffer(outputs, 2, rows * columns * 2);
    GlobalTensor<uint16_t> input, output;
    const int64_t elements = batches * sequence * axis * features;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source), elements);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(destination), elements * repeats);
    const int64_t rowTiles = (sequence - 1) / rows + 1;
    const int64_t columnTiles = (features - 1) / columns + 1;
    const int64_t tasks = batches * axis * rowTiles * columnTiles;
    const int64_t pitch = axis * repeats * features;
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const int64_t row = task % rowTiles * rows;
        const int64_t column = task / rowTiles % columnTiles * columns;
        const int64_t slice = task / rowTiles / columnTiles;
        const int64_t batch = slice / axis;
        const int64_t head = slice % axis;
        const uint16_t height = sequence - row < rows ? sequence - row : rows;
        const uint16_t width = features - column < columns ? features - column : columns;
        const int64_t srcBase = (slice * features + column) * sequence + row;
        const int64_t dstBase = (batch * sequence + row) * pitch + head * repeats * features + column;
        auto loaded = inputs.AllocTensor<uint16_t>();
        LoadTile(loaded, input, srcBase, sequence, height, width);
        inputs.EnQue(loaded);
        auto src = inputs.DeQue<uint16_t>();
        auto dst = outputs.AllocTensor<uint16_t>();
        TransposeTile(dst, src);
        outputs.EnQue(dst);
        inputs.FreeTensor(src);
        auto ready = outputs.DeQue<uint16_t>();
        StoreTile(output, ready, dstBase, pitch, features, repeats, height, width);
        outputs.FreeTensor(ready);
    }
}
