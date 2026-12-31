#include "kernel_operator.h"

using namespace AscendC;

template <HardEvent event>
__aicore__ inline void synchronizePad() {
    auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

extern "C" __global__ __aicore__ void pad_permuted(
    GM_ADDR input, GM_ADDR output, int64_t batches, int64_t rows,
    int64_t paddedRows, int64_t columns) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    TPipe pipe;
    TQue<TPosition::VECIN, 2> incoming;
    TQue<TPosition::VECOUT, 2> outgoing;
    TBuf<TPosition::VECCALC> indexBuffer;
    pipe.InitBuffer(incoming, 2, 4096);
    pipe.InitBuffer(outgoing, 2, 4096);
    pipe.InitBuffer(indexBuffer, 4096);
    auto offsets = indexBuffer.Get<uint32_t>();
    for (uint32_t index = 0; index < 1024; ++index) {
        offsets.SetValue(index, ((index % 32) * 32 + index / 32) * 4);
    }
    synchronizePad<HardEvent::S_V>();
    const int64_t rowTiles = (paddedRows + 31) / 32;
    const int64_t columnTiles = (columns + 31) / 32;
    const int64_t tiles = batches * rowTiles * columnTiles;
    for (int64_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
        const int64_t batch = tile / (rowTiles * columnTiles);
        const int64_t row = tile / columnTiles % rowTiles * 32;
        const int64_t column = tile % columnTiles * 32;
        const uint32_t height = paddedRows - row < 32 ? paddedRows - row : 32;
        const uint32_t width = columns - column < 32 ? columns - column : 32;
        const uint32_t valid = row >= rows ? 0 : (rows - row < 32 ? rows - row : 32);
        auto result = outgoing.AllocTensor<float>();
        if (valid != 0) {
            auto local = incoming.AllocTensor<float>();
            DataCopyExtParams load{static_cast<uint16_t>(width), valid * 4,
                static_cast<uint32_t>((rows - valid) * 4), (32 - valid) / 8, 0};
            DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
            DataCopyPad(local, source[(batch * columns + column) * rows + row], load, padding);
            incoming.EnQue(local);
            auto ready = incoming.DeQue<float>();
            Gather(result, ready, offsets, 0u, valid * 32);
            incoming.FreeTensor(ready);
        }
        if (height > valid) {
            Duplicate(result[valid * 32], 0.0f, static_cast<int32_t>((height - valid) * 32));
        }
        outgoing.EnQue(result);
        auto ready = outgoing.DeQue<float>();
        DataCopyExtParams store{static_cast<uint16_t>(height), width * 4,
            (32 - width) / 8, static_cast<uint32_t>((columns - width) * 4), 0};
        DataCopyPad(destination[(batch * paddedRows + row) * columns + column], ready, store);
        outgoing.FreeTensor(ready);
    }
}

extern "C" __global__ __aicore__ void pad_strided(
    GM_ADDR input, GM_ADDR output, int64_t rows, int64_t rowStride,
    int64_t elementStride, uint32_t width, uint32_t paddedWidth, uint32_t left) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (paddedWidth * 4 + 31) / 32 * 32);
    auto local = storage.Get<float>();
    const DataCopyExtParams store{1, paddedWidth * 4, 0, 0, 0};
    for (int64_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        if (row >= GetBlockNum()) {
            synchronizePad<HardEvent::MTE3_S>();
        }
        for (uint32_t column = 0; column < left; ++column) {
            local.SetValue(column, 0.0f);
        }
        for (uint32_t column = 0; column < width; ++column) {
            local.SetValue(left + column, source.GetValue(row * rowStride + column * elementStride));
        }
        for (uint32_t column = left + width; column < paddedWidth; ++column) {
            local.SetValue(column, 0.0f);
        }
        synchronizePad<HardEvent::S_MTE3>();
        DataCopyPad(destination[row * paddedWidth], local, store);
    }
}
