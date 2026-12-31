#include "kernel_operator.h"
#include "config.h"

using namespace AscendC;

namespace {
constexpr int32_t tileChannels = KANON_TUNE_TILE_C;
constexpr int32_t capacity = tileChannels * 8;
using InputQueue = TQue<QuePosition::VECIN, 2>;

template<bool HasBias>
class ShortDepthwise {
    InputQueue inputQueue, weightQueue, biasQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> inputFloat, weightFloat, biasFloat;
    TBuf<TPosition::VECCALC> inputOffsets, weightOffsets, biasOffsets, product, operand, accumulator;
    GlobalTensor<bfloat16_t> input, weight, bias, output;
    int32_t length, taps, outLength;

    __aicore__ inline void Load(InputQueue& queue, GlobalTensor<bfloat16_t>& source,
                               int64_t start, int32_t count) {
        auto local = queue.AllocTensor<bfloat16_t>();
        if ((count & 15) == 0 && (reinterpret_cast<uint64_t>(source.GetPhyAddr(start)) & 31) == 0) {
            DataCopy(local, source[start], count);
        } else {
            DataCopyExtParams params{1, uint32_t(count * 2), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> padding{false, 0, 0, 0};
            DataCopyPad(local, source[start], params, padding);
        }
        queue.EnQue(local);
    }

    __aicore__ inline void Convert(InputQueue& queue, LocalTensor<float> destination, int32_t count) {
        auto packed = queue.DeQue<bfloat16_t>();
        Cast(destination, packed, RoundMode::CAST_NONE, count);
        queue.FreeTensor(packed);
    }

    __aicore__ inline void Store(int64_t start, int32_t count, LocalTensor<float> sum) {
        auto packed = outputQueue.AllocTensor<bfloat16_t>();
        Cast(packed, sum, RoundMode::CAST_RINT, count);
        outputQueue.EnQue(packed);
        auto ready = outputQueue.DeQue<bfloat16_t>();
        if ((count & 15) == 0 && (reinterpret_cast<uint64_t>(output.GetPhyAddr(start)) & 31) == 0) {
            DataCopy(output[start], ready, count);
        } else {
            DataCopyExtParams params{1, uint32_t(count * 2), 0, 0, 0};
            DataCopyPad(output[start], ready, params);
        }
        outputQueue.FreeTensor(ready);
    }

public:
    __aicore__ static inline void MakeOffsets(LocalTensor<int32_t> inputIndex, LocalTensor<int32_t> weightIndex,
                                              TBuf<TPosition::VECCALC>& biasOffsets, int32_t length,
                                              int32_t taps, int32_t outLength) {
        LocalTensor<int32_t> biasIndex;
        if constexpr (HasBias) biasIndex = biasOffsets.Get<int32_t>();
        for (int32_t channel = 0; channel < 8; ++channel) {
            for (int32_t time = 0; time < outLength; ++time) {
                const int32_t lane = channel * outLength + time;
                inputIndex.SetValue(lane, 4 * (channel * length + time));
                weightIndex.SetValue(lane, 4 * channel * taps);
                if constexpr (HasBias) biasIndex.SetValue(lane, 4 * channel);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (int32_t channels = 8; channels < tileChannels; channels *= 2) {
            const int32_t lanes = channels * outLength;
            Adds(inputIndex[lanes], inputIndex, int32_t(4 * channels * length), lanes);
            Adds(weightIndex[lanes], weightIndex, int32_t(4 * channels * taps), lanes);
            if constexpr (HasBias) {
                Adds(biasIndex[lanes], biasIndex, int32_t(4 * channels), lanes);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Run(TPipe& pipe, GM_ADDR inputPtr, GM_ADDR weightPtr, GM_ADDR biasPtr,
                               GM_ADDR outputPtr, int64_t tiles, int64_t channels,
                               int32_t inputLength, int32_t kernelLength) {
        length = inputLength;
        taps = kernelLength;
        outLength = length - taps + 1;
        const int64_t tilesPerBatch = (channels + tileChannels - 1) / tileChannels;
        const int64_t batches = tiles / tilesPerBatch;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputPtr), batches * channels * length);
        weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weightPtr), channels * taps);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outputPtr), batches * channels * outLength);
        pipe.InitBuffer(inputQueue, 2, capacity * 2);
        pipe.InitBuffer(weightQueue, 2, capacity * 2);
        pipe.InitBuffer(outputQueue, 2, capacity * 2);
        pipe.InitBuffer(inputFloat, capacity * 4);
        pipe.InitBuffer(weightFloat, capacity * 4);
        pipe.InitBuffer(inputOffsets, capacity * 4);
        pipe.InitBuffer(weightOffsets, capacity * 4);
        pipe.InitBuffer(product, capacity * 4);
        pipe.InitBuffer(operand, capacity * 4);
        pipe.InitBuffer(accumulator, capacity * 4);
        if constexpr (HasBias) {
            bias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(biasPtr), channels);
            pipe.InitBuffer(biasQueue, 2, tileChannels * 2);
            pipe.InitBuffer(biasFloat, tileChannels * 4);
            pipe.InitBuffer(biasOffsets, capacity * 4);
        }
        auto inputValues = inputFloat.Get<float>();
        auto weightValues = weightFloat.Get<float>();
        auto inputIndex = inputOffsets.Get<int32_t>();
        auto weightIndex = weightOffsets.Get<int32_t>();
        auto left = product.Get<float>();
        auto right = operand.Get<float>();
        auto sum = accumulator.Get<float>();
        MakeOffsets(inputIndex, weightIndex, biasOffsets, length, taps, outLength);
        for (int64_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            const int64_t batch = tile / tilesPerBatch;
            const int64_t first = (tile % tilesPerBatch) * tileChannels;
            const int64_t row = batch * channels + first;
            const int32_t count = channels - first < tileChannels ? int32_t(channels - first) : tileChannels;
            const int32_t lanes = count * outLength;
            Load(inputQueue, input, row * length, count * length);
            Load(weightQueue, weight, first * taps, count * taps);
            if constexpr (HasBias) Load(biasQueue, bias, first, count);
            Convert(inputQueue, inputValues, count * length);
            Convert(weightQueue, weightValues, count * taps);
            if constexpr (HasBias) Convert(biasQueue, biasFloat.Get<float>(), count);
            Duplicate(sum, 0.0f, lanes);
            PipeBarrier<PIPE_V>();
            for (int32_t tap = 0; tap < taps; ++tap) {
                const uint32_t tapBytes = uint32_t(tap * 4);
                Gather(left, inputValues, inputIndex.ReinterpretCast<uint32_t>(), tapBytes, lanes);
                Gather(right, weightValues, weightIndex.ReinterpretCast<uint32_t>(), tapBytes, lanes);
                PipeBarrier<PIPE_V>();
                Mul(left, left, right, lanes);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, left, lanes);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (HasBias) {
                Gather(right, biasFloat.Get<float>(), biasOffsets.Get<uint32_t>(), 0U, lanes);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, right, lanes);
                PipeBarrier<PIPE_V>();
            }
            Store(row * outLength, lanes, sum);
            PipeBarrier<PIPE_V>();
        }
    }
};

template<bool HasBias>
class ShortDepthwiseSingle {
    TBuf<TPosition::VECIN> inputPacked, weightPacked, biasPacked;
    TBuf<TPosition::VECOUT> outputPacked;
    TBuf<TPosition::VECCALC> inputFloat, weightFloat, biasFloat;
    TBuf<TPosition::VECCALC> inputOffsets, weightOffsets, biasOffsets, product, operand, accumulator;
    GlobalTensor<bfloat16_t> input, weight, bias, output;

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR inputPtr, GM_ADDR weightPtr, GM_ADDR biasPtr,
                               GM_ADDR outputPtr, int32_t channels, int32_t length, int32_t taps) {
        constexpr int32_t ubBytes = capacity * (3 * 2 + 7 * 4) +
                                    (HasBias ? tileChannels * 6 + capacity * 4 : 0);
        static_assert(ubBytes <= 157286);
        const int32_t row = GetBlockIdx() * tileChannels;
        const int32_t first = row % channels;
        const int32_t outLength = length - taps + 1;
        const int32_t lanes = tileChannels * outLength;
        const int32_t inputCount = tileChannels * length;
        const int32_t weightCount = tileChannels * taps;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputPtr) + row * length, inputCount);
        weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weightPtr) + first * taps, weightCount);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outputPtr) + row * outLength, lanes);
        pipe.InitBuffer(inputPacked, capacity * 2);
        pipe.InitBuffer(weightPacked, capacity * 2);
        pipe.InitBuffer(outputPacked, capacity * 2);
        pipe.InitBuffer(inputFloat, capacity * 4);
        pipe.InitBuffer(weightFloat, capacity * 4);
        pipe.InitBuffer(inputOffsets, capacity * 4);
        pipe.InitBuffer(weightOffsets, capacity * 4);
        pipe.InitBuffer(product, capacity * 4);
        pipe.InitBuffer(operand, capacity * 4);
        pipe.InitBuffer(accumulator, capacity * 4);
        if constexpr (HasBias) {
            bias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(biasPtr) + first, tileChannels);
            pipe.InitBuffer(biasPacked, tileChannels * 2);
            pipe.InitBuffer(biasFloat, tileChannels * 4);
            pipe.InitBuffer(biasOffsets, capacity * 4);
        }
        auto packedInput = inputPacked.Get<bfloat16_t>();
        auto packedWeight = weightPacked.Get<bfloat16_t>();
        DataCopy(packedInput, input, inputCount);
        DataCopy(packedWeight, weight, weightCount);
        if constexpr (HasBias) DataCopy(biasPacked.Get<bfloat16_t>(), bias, tileChannels);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto inputIndex = inputOffsets.Get<int32_t>();
        auto weightIndex = weightOffsets.Get<int32_t>();
        ShortDepthwise<HasBias>::MakeOffsets(inputIndex, weightIndex, biasOffsets, length, taps, outLength);
        auto inputValues = inputFloat.Get<float>();
        auto weightValues = weightFloat.Get<float>();
        auto left = product.Get<float>();
        auto right = operand.Get<float>();
        auto sum = accumulator.Get<float>();
        Duplicate(sum, 0.0f, lanes);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(inputValues, packedInput, RoundMode::CAST_NONE, inputCount);
        Cast(weightValues, packedWeight, RoundMode::CAST_NONE, weightCount);
        if constexpr (HasBias) {
            Cast(biasFloat.Get<float>(), biasPacked.Get<bfloat16_t>(), RoundMode::CAST_NONE, tileChannels);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t tap = 0; tap < taps; ++tap) {
            const uint32_t tapBytes = uint32_t(tap * 4);
            Gather(left, inputValues, inputIndex.ReinterpretCast<uint32_t>(), tapBytes, lanes);
            Gather(right, weightValues, weightIndex.ReinterpretCast<uint32_t>(), tapBytes, lanes);
            PipeBarrier<PIPE_V>();
            Mul(left, left, right, lanes);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, left, lanes);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (HasBias) {
            Gather(right, biasFloat.Get<float>(), biasOffsets.Get<uint32_t>(), 0U, lanes);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, right, lanes);
            PipeBarrier<PIPE_V>();
        }
        auto packedOutput = outputPacked.Get<bfloat16_t>();
        Cast(packedOutput, sum, RoundMode::CAST_RINT, lanes);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output, packedOutput, lanes);
    }
};
}

extern "C" __global__ __aicore__ void short_depthwise_single(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, int32_t channels,
    int32_t length, int32_t taps, int32_t hasBias) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    if (hasBias) {
        ShortDepthwiseSingle<true> kernel;
        kernel.Run(pipe, input, weight, bias, output, channels, length, taps);
    } else {
        ShortDepthwiseSingle<false> kernel;
        kernel.Run(pipe, input, weight, bias, output, channels, length, taps);
    }
}

extern "C" __global__ __aicore__ void short_depthwise(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, int64_t tiles,
    int64_t channels, int32_t length, int32_t taps, int32_t hasBias) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    if (hasBias) {
        ShortDepthwise<true> kernel;
        kernel.Run(pipe, input, weight, bias, output, tiles, channels, length, taps);
    } else {
        ShortDepthwise<false> kernel;
        kernel.Run(pipe, input, weight, bias, output, tiles, channels, length, taps);
    }
}
