#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t TILE = 8192;
constexpr uint32_t LANES = 64;
constexpr uint32_t BATCH = 64;

template <HardEvent event>
__aicore__ inline void Fence(TPipe& pipe)
{
    auto id = pipe.FetchEventID(event);
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

template <bool aligned>
__aicore__ inline void TileSum(LocalTensor<float> input, LocalTensor<float> partial,
                               LocalTensor<float> result, uint32_t count)
{
    uint32_t groups = count / LANES;
    if (groups != 0) {
        ReduceRepeat<ReduceType::SUM>(partial, input, 64, groups, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        if (groups > LANES) {
            Add(partial, partial, partial[LANES], groups - LANES);
            PipeBarrier<PIPE_V>();
            groups = LANES;
        }
        ReduceRepeat<ReduceType::SUM>(result, partial, static_cast<int32_t>(groups), 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }
    if constexpr (!aligned) {
        uint32_t tail = count % LANES;
        if (tail != 0) {
            auto last = input[count - tail];
            if (groups == 0) {
                ReduceRepeat<ReduceType::SUM>(result, last, static_cast<int32_t>(tail), 1, 1, 1, 8);
            } else {
                ReduceRepeat<ReduceType::SUM>(partial, last, static_cast<int32_t>(tail), 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Add(result, result, partial, 1);
            }
            PipeBarrier<PIPE_V>();
        }
    }
}

class StreamingMean {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<float> source;
    GlobalTensor<float> destination;

    __aicore__ inline void Load(int64_t offset, uint32_t count)
    {
        auto tile = inputs.AllocTensor<float>();
        if ((count & 7) == 0 && (reinterpret_cast<uint64_t>(source.GetPhyAddr(offset)) & 31) == 0) {
            DataCopy(tile, source[offset], count);
        } else {
            DataCopyExtParams params{1, count * 4, 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(tile, source[offset], params, pad);
        }
        inputs.EnQue(tile);
    }

public:
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR output, int64_t rows, int64_t width, float inverse)
    {
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
        pipe.InitBuffer(inputs, 2, TILE * sizeof(float));
        pipe.InitBuffer(outputs, 2, BATCH * sizeof(float));
        pipe.InitBuffer(scratch, 144 * sizeof(float));
        auto partial = scratch.Get<float>();
        auto sum = partial[128];
        auto accumulator = partial[136];
        int64_t core = GetBlockIdx();
        int64_t cores = GetBlockNum();
        int64_t base = rows / cores;
        int64_t extra = rows % cores;
        int64_t begin = core * base + (core < extra ? core : extra);
        int64_t end = begin + base + (core < extra);
        uint32_t first = width < TILE ? static_cast<uint32_t>(width) : TILE;
        if (begin == end) return;
        Load(begin * width, first);
        for (int64_t batch = begin; batch < end; batch += BATCH) {
            uint32_t size = end - batch < BATCH ? static_cast<uint32_t>(end - batch) : BATCH;
            auto packed = outputs.AllocTensor<float>();
            Fence<HardEvent::V_S>(pipe);
            for (uint32_t index = 0; index < size; ++index) {
                int64_t row = batch + index;
                for (int64_t pos = 0; pos < width; pos += TILE) {
                    int64_t remaining = width - pos;
                    uint32_t count = remaining < TILE ? static_cast<uint32_t>(remaining) : TILE;
                    if (remaining > TILE) {
                        int64_t next = remaining - TILE;
                        Load(row * width + pos + TILE, next < TILE ? static_cast<uint32_t>(next) : TILE);
                    } else if (row + 1 < end) {
                        Load((row + 1) * width, first);
                    }
                    auto tile = inputs.DeQue<float>();
                    if (pos == 0) {
                        TileSum<false>(tile, partial, accumulator, count);
                    } else {
                        TileSum<false>(tile, partial, sum, count);
                        Add(accumulator, accumulator, sum, 1);
                        PipeBarrier<PIPE_V>();
                    }
                    inputs.FreeTensor(tile);
                }
                Fence<HardEvent::V_S>(pipe);
                packed.SetValue(index, accumulator.GetValue(0) * inverse);
                Fence<HardEvent::S_V>(pipe);
            }
            outputs.EnQue(packed);
            auto ready = outputs.DeQue<float>();
            if ((batch & 7) == 0 && (size & 7) == 0) {
                DataCopy(destination[batch], ready, size);
            } else {
                DataCopyExtParams params{1, size * 4, 0, 0, 0};
                DataCopyPad(destination[batch], ready, params);
            }
            outputs.FreeTensor(ready);
        }
    }
};
}

extern "C" __global__ __aicore__ void mean_grouped(GM_ADDR input, GM_ADDR output,
                                                  uint32_t width, float inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t groupRows = 8;
    constexpr uint32_t partialSize = TILE / groupRows / LANES;
    const uint32_t groups = width / LANES;
    TPipe pipe;
    TBuf<QuePosition::VECIN> inputBuffer;
    TBuf<QuePosition::VECCALC> scratch;
    TBuf<QuePosition::VECOUT> outputBuffer;
    pipe.InitBuffer(inputBuffer, TILE * sizeof(float));
    pipe.InitBuffer(scratch, 4 * LANES * sizeof(float));
    pipe.InitBuffer(outputBuffer, groupRows * sizeof(float));
    GlobalTensor<float> source;
    GlobalTensor<float> destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    auto tile = inputBuffer.Get<float>();
    auto partial = scratch.Get<float>();
    auto packed = outputBuffer.Get<float>();
    uint32_t firstRow = GetBlockIdx() * groupRows;
    DataCopy(tile, source[firstRow * width], groupRows * width);
    Fence<HardEvent::MTE2_V>(pipe);
    if (groups != 0 && groupRows % groups == 0) {
        ReduceRepeat<ReduceType::SUM>(partial, tile, 64, groupRows * groups, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        auto rows = partial;
        if (groups < groupRows) {
            auto expanded = partial[LANES];
            auto lanes = scratch.Get<int32_t>()[2 * LANES];
            auto offsets = scratch.Get<int32_t>()[3 * LANES];
            auto mask = expanded.ReinterpretCast<int32_t>();
            CreateVecIndex(lanes, 0, LANES);
            Duplicate(mask, static_cast<int32_t>(groups - 1), LANES);
            PipeBarrier<PIPE_V>();
            ShiftRight(offsets, lanes, 3, LANES);
            And(lanes.ReinterpretCast<uint16_t>(), lanes.ReinterpretCast<uint16_t>(),
                mask.ReinterpretCast<uint16_t>(), 2 * LANES);
            PipeBarrier<PIPE_V>();
            Muls(offsets, offsets, static_cast<int32_t>(groups * sizeof(float)), LANES);
            ShiftLeft(lanes, lanes, 2, LANES);
            PipeBarrier<PIPE_V>();
            Add(offsets, offsets, lanes, LANES);
            PipeBarrier<PIPE_V>();
            Gather(expanded, partial, offsets.ReinterpretCast<uint32_t>(), 0, LANES);
            PipeBarrier<PIPE_V>();
            rows = expanded;
        }
        ReduceRepeat<ReduceType::SUM>(packed, rows, static_cast<int32_t>(groups), 8, 1, 1, 1);
    } else {
        for (uint32_t index = 0; index < groupRows; ++index) {
            ReduceRepeat<ReduceType::SUM>(partial[index * partialSize], tile[index * width], 64, groups, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        ReduceRepeat<ReduceType::SUM>(packed, partial, static_cast<int32_t>(groups), 8, 1, 1, 2);
    }
    PipeBarrier<PIPE_V>();
    Muls(packed, packed, inverse, groupRows);
    Fence<HardEvent::V_MTE3>(pipe);
    DataCopy(destination[firstRow], packed, groupRows);
}

extern "C" __global__ __aicore__ void mean_single(GM_ADDR input, GM_ADDR output,
                                                 uint32_t width, float inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<QuePosition::VECIN> inputBuffer;
    TBuf<QuePosition::VECCALC> scratch;
    TBuf<QuePosition::VECOUT> outputBuffer;
    pipe.InitBuffer(inputBuffer, TILE * sizeof(float));
    pipe.InitBuffer(scratch, 128 * sizeof(float));
    pipe.InitBuffer(outputBuffer, 32);
    GlobalTensor<float> source;
    GlobalTensor<float> destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    auto tile = inputBuffer.Get<float>();
    auto partial = scratch.Get<float>();
    auto result = outputBuffer.Get<float>();
    DataCopy(tile, source[0], width);
    Fence<HardEvent::MTE2_V>(pipe);
    TileSum<true>(tile, partial, result, width);
    Muls(result, result, inverse, 1);
    Fence<HardEvent::V_MTE3>(pipe);
    DataCopyExtParams params{1, 4, 0, 0, 0};
    DataCopyPad(destination[0], result, params);
}

extern "C" __global__ __aicore__ void mean_small(GM_ADDR input, GM_ADDR output,
                                                uint32_t rows, uint32_t width, float inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<QuePosition::VECIN> inputBuffer;
    TBuf<QuePosition::VECCALC> scratch;
    TBuf<QuePosition::VECOUT> outputBuffer;
    pipe.InitBuffer(inputBuffer, TILE * sizeof(float));
    pipe.InitBuffer(scratch, 128 * sizeof(float));
    pipe.InitBuffer(outputBuffer, 32);
    GlobalTensor<float> source;
    GlobalTensor<float> destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    auto tile = inputBuffer.Get<float>();
    auto partial = scratch.Get<float>();
    auto result = outputBuffer.Get<float>();
    uint32_t step = GetBlockNum();
    for (uint32_t row = GetBlockIdx(); row < rows; row += step) {
        DataCopy(tile, source[row * width], width);
        Fence<HardEvent::MTE2_V>(pipe);
        TileSum<true>(tile, partial, result, width);
        Muls(result, result, inverse, 1);
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopyExtParams params{1, 4, 0, 0, 0};
        DataCopyPad(destination[row], result, params);
        if (row + step < rows) {
            Fence<HardEvent::V_MTE2>(pipe);
            Fence<HardEvent::MTE3_V>(pipe);
        }
    }
}

extern "C" __global__ __aicore__ void mean_stream(GM_ADDR input, GM_ADDR output,
                                                 int64_t rows, int64_t width, float inverse)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    StreamingMean kernel;
    kernel.Run(input, output, rows, width, inverse);
}
