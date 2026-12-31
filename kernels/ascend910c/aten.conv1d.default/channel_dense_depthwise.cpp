#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t width = 64;
constexpr int32_t tileSize = width * width;
constexpr int32_t inputSize = (width + 7) * width;
constexpr int32_t weightSize = 8 * width;
constexpr int32_t stagingSize = inputSize + weightSize + width;
constexpr int32_t ubBytes = 4 * stagingSize + 4 * tileSize + 4 * inputSize +
                            4 * (2 * weightSize + 2 * width + 2 * tileSize) + 2 * tileSize;
static_assert(ubBytes <= 157286);

class ChannelDenseDepthwise {
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> inputFloat, weightFloat, tapFloat, biasFloat, offsets;
    TBuf<TPosition::VECCALC> accumulator, product, rounded;
    GlobalTensor<bfloat16_t> input, weight, bias, output;

    __aicore__ inline void LoadRows(LocalTensor<bfloat16_t> destination,
                                    GlobalTensor<bfloat16_t>& source, int64_t start,
                                    int64_t pitch, int32_t rows, int32_t count) {
        DataCopyPadExtParams<bfloat16_t> padding{false, 0, 0, 0};
        if (rows == 1 || pitch - count <= 0x7fffffffLL) {
            DataCopyExtParams params{uint16_t(rows), uint32_t(count * 2),
                rows == 1 ? 0U : uint32_t((pitch - count) * 2),
                rows == 1 ? 0U : uint32_t((width - count) / 16), 0};
            DataCopyPad(destination, source[start], params, padding);
        } else {
            DataCopyExtParams params{1, uint32_t(count * 2), 0, 0, 0};
            for (int32_t row = 0; row < rows; ++row) {
                DataCopyPad(destination[row * width], source[start + row * pitch], params, padding);
            }
        }
    }

    __aicore__ inline void Store(int64_t start, int64_t pitch, int32_t channels, int32_t times) {
        auto packed = rounded.Get<bfloat16_t>();
        Cast(packed, accumulator.Get<float>(), RoundMode::CAST_RINT, tileSize);
        PipeBarrier<PIPE_V>();
        auto result = outputQueue.AllocTensor<bfloat16_t>();
        auto source = packed.ReinterpretCast<uint16_t>();
        auto destination = result.ReinterpretCast<uint16_t>();
        TransDataTo5HDParams transpose{false, false, 4, 64, 1};
        for (int32_t time = 0; time < width; time += 16) {
            LocalTensor<uint16_t> srcList[16], dstList[16];
            for (int32_t lane = 0; lane < 16; ++lane) {
                srcList[lane] = source[(time + lane) * width];
                dstList[lane] = destination[lane * width + time];
            }
            TransDataTo5HD<uint16_t>(dstList, srcList, transpose);
        }
        outputQueue.EnQue(result);
        auto ready = outputQueue.DeQue<bfloat16_t>();
        if (pitch - times <= 0x7fffffffLL) {
            DataCopyExtParams params{uint16_t(channels), uint32_t(times * 2),
                uint32_t((width - times) / 16), uint32_t((pitch - times) * 2), 0};
            DataCopyPad(output[start], ready, params);
        } else {
            DataCopyExtParams params{1, uint32_t(times * 2), 0, 0, 0};
            for (int32_t channel = 0; channel < channels; ++channel) {
                DataCopyPad(output[start + channel * pitch], ready[channel * width], params);
            }
        }
        outputQueue.FreeTensor(ready);
    }

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR inputPtr, GM_ADDR weightPtr, GM_ADDR biasPtr,
                               GM_ADDR outputPtr, int64_t tiles, int64_t channels, int64_t length,
                               int64_t outLength, int64_t batchStride, int64_t pad,
                               int32_t taps, int32_t hasBias) {
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputPtr));
        weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weightPtr));
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(biasPtr));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outputPtr));
        pipe.InitBuffer(inputQueue, 2, stagingSize * 2);
        pipe.InitBuffer(outputQueue, 2, tileSize * 2);
        pipe.InitBuffer(inputFloat, inputSize * 4);
        pipe.InitBuffer(weightFloat, weightSize * 4);
        pipe.InitBuffer(tapFloat, weightSize * 4);
        pipe.InitBuffer(biasFloat, width * 4);
        pipe.InitBuffer(offsets, width * 4);
        pipe.InitBuffer(accumulator, tileSize * 4);
        pipe.InitBuffer(product, tileSize * 4);
        pipe.InitBuffer(rounded, tileSize * 2);
        auto index = offsets.Get<uint32_t>();
        for (int32_t lane = 0; lane < width; ++lane) {
            index.SetValue(lane, uint32_t(lane * taps * 4));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        auto samples = inputFloat.Get<float>();
        auto weights = weightFloat.Get<float>();
        auto coefficients = tapFloat.Get<float>();
        auto sum = accumulator.Get<float>();
        auto partial = product.Get<float>();
        auto biases = biasFloat.Get<float>();
        const int64_t channelTiles = 1 + (channels - 1) / width;
        const int64_t timeTiles = 1 + (outLength - 1) / width;
        BinaryRepeatParams broadcast{1, 1, 1, 8, 8, 0};
        for (int64_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            const int64_t channel = (tile % channelTiles) * width;
            const int64_t temporal = tile / channelTiles;
            const int64_t batch = temporal / timeTiles;
            const int64_t time = (temporal % timeTiles) * width;
            const int32_t count = channels - channel < width ? int32_t(channels - channel) : width;
            const int32_t times = outLength - time < width ? int32_t(outLength - time) : width;
            const int64_t origin = time - pad;
            const int64_t first = origin < 0 ? 0 : origin;
            const int64_t end = origin + times + taps - 1;
            const int64_t last = end < length ? end : length;
            const int32_t rows = last > first ? int32_t(last - first) : 0;
            auto staging = inputQueue.AllocTensor<bfloat16_t>();
            if (rows > 0) {
                LoadRows(staging, input, batch * batchStride + first * channels + channel,
                         channels, rows, count);
            }
            LoadRows(staging[inputSize], weight, channel * taps, count * taps, 1, count * taps);
            if (hasBias) LoadRows(staging[inputSize + weightSize], bias, channel, count, 1, count);
            inputQueue.EnQue(staging);
            auto loaded = inputQueue.DeQue<bfloat16_t>();
            if (rows > 0) Cast(samples, loaded, RoundMode::CAST_NONE, rows * width);
            Cast(weights, loaded[inputSize], RoundMode::CAST_NONE, count * taps);
            if (hasBias) Cast(biases, loaded[inputSize + weightSize], RoundMode::CAST_NONE, count);
            inputQueue.FreeTensor(loaded);
            Duplicate(sum, 0.0f, tileSize);
            PipeBarrier<PIPE_V>();
            for (int32_t tap = 0; tap < taps; ++tap) {
                Gather(coefficients[tap * width], weights, index, uint32_t(tap * 4), count);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t tap = 0; tap < taps; ++tap) {
                const int64_t start = origin + tap;
                const int64_t low = start < first ? first : start;
                const int64_t high = start + times < last ? start + times : last;
                if (low >= high) continue;
                const int32_t dest = int32_t(low - start) * width;
                const int32_t src = int32_t(low - first) * width;
                const int32_t repeats = int32_t(high - low);
                Mul(partial, samples[src], coefficients[tap * width], uint64_t(width),
                    uint8_t(repeats), broadcast);
                PipeBarrier<PIPE_V>();
                Add(sum[dest], sum[dest], partial, repeats * width);
                PipeBarrier<PIPE_V>();
            }
            if (hasBias) {
                Add(sum, sum, biases, uint64_t(width), uint8_t(times), broadcast);
                PipeBarrier<PIPE_V>();
            }
            Store((batch * channels + channel) * outLength + time, outLength, count, times);
            PipeBarrier<PIPE_V>();
        }
    }
};
}

extern "C" __global__ __aicore__ void channel_dense_depthwise(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, int64_t tiles,
    int64_t channels, int64_t length, int64_t outLength, int64_t batchStride,
    int64_t pad, int32_t taps, int32_t hasBias) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    ChannelDenseDepthwise kernel;
    kernel.Run(pipe, input, weight, bias, output, tiles, channels, length, outLength,
               batchStride, pad, taps, hasBias);
}
