#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t Tile = 8192;
constexpr uint32_t TileBytes = Tile * sizeof(float);

__aicore__ inline void LoadTile(LocalTensor<float> local, GlobalTensor<float> global,
                                uint32_t count, bool aligned) {
    if (aligned && count % 8 == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, count * 4U, 0, 0, 0};
        DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
        DataCopyPad(local, global, params, padding);
    }
}

__aicore__ inline void StoreTile(GlobalTensor<float> global, LocalTensor<float> local,
                                 uint32_t count, bool aligned) {
    if (aligned && count % 8 == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, count * 4U, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

template <bool InverseRoot>
__aicore__ inline void SingleTile(GM_ADDR input, GM_ADDR output, uint32_t count) {
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), count);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), count);
    LocalTensor<float> values(TPosition::VECCALC, 0, Tile);
    LocalTensor<float> result(TPosition::VECCALC, TileBytes, Tile);
    LoadTile(values, source, count, (reinterpret_cast<uint64_t>(input) & 31) == 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (InverseRoot) {
        Sqrt(result, values, count);
        PipeBarrier<PIPE_V>();
        Duplicate(values, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Div(result, values, result, count);
    } else {
        Mul(result, values, values, count);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreTile(destination, result, count, (reinterpret_cast<uint64_t>(output) & 31) == 0);
}

extern "C" __global__ __aicore__ void pow_square_small(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SingleTile<false>(input, output, count);
}

extern "C" __global__ __aicore__ void pow_square_split(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t halfCount = count / 2;
    const uint32_t byteOffset = GetBlockIdx() * halfCount * sizeof(float);
    SingleTile<false>(input + byteOffset, output + byteOffset, halfCount);
}

extern "C" __global__ __aicore__ void pow_rsqrt_small(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SingleTile<true>(input, output, count);
}

extern "C" __global__ __aicore__ void pow_square_stream(GM_ADDR input, GM_ADDR output, int64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t tiles = (count - 1) / Tile + 1;
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t begin = tiles * core / cores;
    const int64_t end = tiles * (core + 1) / cores;
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
    const bool inputAligned = (reinterpret_cast<uint64_t>(input) & 31) == 0;
    const bool outputAligned = (reinterpret_cast<uint64_t>(output) & 31) == 0;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> reads;
    TQue<QuePosition::VECOUT, 2> writes;
    pipe.InitBuffer(reads, 2, TileBytes);
    pipe.InitBuffer(writes, 2, TileBytes);
    for (int64_t index = begin; index < end; ++index) {
        const int64_t offset = index * Tile;
        const uint32_t length = count - offset < Tile ? static_cast<uint32_t>(count - offset) : Tile;
        auto buffer = reads.AllocTensor<float>();
        LoadTile(buffer, source[offset], length, inputAligned);
        reads.EnQue(buffer);
        auto values = reads.DeQue<float>();
        auto result = writes.AllocTensor<float>();
        Mul(result, values, values, length);
        writes.EnQue(result);
        reads.FreeTensor(values);
        auto ready = writes.DeQue<float>();
        StoreTile(destination[offset], ready, length, outputAligned);
        writes.FreeTensor(ready);
    }
}
