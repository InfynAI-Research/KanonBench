#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileSize = 4096;
enum Operation { Scale, Identity, Divide, Mixed };

template <typename Element>
__aicore__ inline void LoadTile(LocalTensor<Element> local, GlobalTensor<Element> global,
                                uint32_t count, bool aligned) {
    uint32_t bytes = count * sizeof(Element);
    if (aligned && (bytes & 31) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<Element> padding{};
        DataCopyPad(local, global, params, padding);
    }
}

template <typename Element>
__aicore__ inline void StoreTile(GlobalTensor<Element> global, LocalTensor<Element> local,
                                 uint32_t count) {
    uint32_t bytes = count * sizeof(Element);
    if ((bytes & 31) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

template <typename Element, Operation mode, int depth>
__aicore__ inline void ProcessDense(GM_ADDR input, GM_ADDR rhs, GM_ADDR output,
                                    int64_t begin, int64_t length, float scalar) {
    TPipe pipe;
    GlobalTensor<Element> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(input) + begin);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(output) + begin);
    bool aligned = (reinterpret_cast<uint64_t>(input) & 31) == 0;
    if constexpr (mode == Identity) {
        TQueBind<QuePosition::VECIN, QuePosition::VECOUT, depth> transfer;
        pipe.InitBuffer(transfer, depth, tileSize * sizeof(Element));
        for (int64_t offset = 0; offset < length; offset += tileSize) {
            uint32_t count = length - offset < tileSize ? length - offset : tileSize;
            auto buffer = transfer.template AllocTensor<Element>();
            LoadTile(buffer, source[offset], count, aligned);
            transfer.EnQue(buffer);
            auto ready = transfer.template DeQue<Element>();
            StoreTile(destination[offset], ready, count);
            transfer.FreeTensor(ready);
        }
    } else {
        TQue<QuePosition::VECIN, depth> inputQueue;
        TQue<QuePosition::VECOUT, depth> outputQueue;
        TQue<QuePosition::VECIN, depth> rhsQueue;
        TBuf<QuePosition::VECCALC> widened, divisor;
        GlobalTensor<int64_t> denominators;
        pipe.InitBuffer(inputQueue, depth, tileSize * sizeof(Element));
        pipe.InitBuffer(outputQueue, depth, tileSize * sizeof(Element));
        if constexpr (sizeof(Element) == 2) {
            pipe.InitBuffer(widened, tileSize * sizeof(float));
        }
        if constexpr (mode == Mixed || mode == Divide) {
            pipe.InitBuffer(divisor, tileSize * sizeof(float));
        }
        if constexpr (mode == Mixed) {
            denominators.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rhs) + begin);
            pipe.InitBuffer(rhsQueue, depth, tileSize * sizeof(int64_t));
        }
        for (int64_t offset = 0; offset < length; offset += tileSize) {
            uint32_t count = length - offset < tileSize ? length - offset : tileSize;
            auto loaded = inputQueue.template AllocTensor<Element>();
            LoadTile(loaded, source[offset], count, aligned);
            inputQueue.EnQue(loaded);
            if constexpr (mode == Mixed) {
                auto integers = rhsQueue.template AllocTensor<int64_t>();
                LoadTile(integers, denominators[offset], count,
                         (reinterpret_cast<uint64_t>(rhs) & 31) == 0);
                rhsQueue.EnQue(integers);
            }
            auto numerator = inputQueue.template DeQue<Element>();
            auto result = outputQueue.template AllocTensor<Element>();
            if constexpr (mode == Mixed) {
                auto integers = rhsQueue.template DeQue<int64_t>();
                auto converted = divisor.Get<float>();
                Cast(converted, integers, RoundMode::CAST_RINT, count);
                rhsQueue.FreeTensor(integers);
                Div(result, numerator, converted, count);
            } else if constexpr (sizeof(Element) == 2) {
                auto values = widened.Get<float>();
                Cast(values, numerator, RoundMode::CAST_NONE, count);
                if constexpr (mode == Scale) {
                    Muls(values, values, scalar, count);
                } else {
                    auto original = divisor.Get<float>();
                    Duplicate(original, scalar, count);
                    Div(values, values, original, count);
                }
                Cast(result, values, RoundMode::CAST_RINT, count);
            } else if constexpr (mode == Scale) {
                Muls(result, numerator, scalar, count);
            } else {
                auto original = divisor.Get<float>();
                Duplicate(original, scalar, count);
                Div(result, numerator, original, count);
            }
            inputQueue.FreeTensor(numerator);
            outputQueue.EnQue(result);
            auto ready = outputQueue.template DeQue<Element>();
            StoreTile(destination[offset], ready, count);
            outputQueue.FreeTensor(ready);
            if constexpr (depth == 1) break;
        }
    }
}

template <typename Element, Operation mode>
__aicore__ inline void Dense(GM_ADDR input, GM_ADDR rhs, GM_ADDR output,
                             int64_t count, float scalar) {
    constexpr int64_t groupSize = 256 / sizeof(Element);
    int64_t groups = (count - 1) / groupSize + 1;
    int64_t blocks = GetBlockNum();
    int64_t index = GetBlockIdx();
    int64_t base = groups / blocks;
    int64_t extra = groups % blocks;
    int64_t begin = (index * base + (index < extra ? index : extra)) * groupSize;
    int64_t length = (base + (index < extra)) * groupSize;
    if (length > count - begin) length = count - begin;
    if (length <= tileSize) {
        ProcessDense<Element, mode, 1>(input, rhs, output, begin, length, scalar);
    } else {
        ProcessDense<Element, mode, 2>(input, rhs, output, begin, length, scalar);
    }
}
}

extern "C" __global__ __aicore__ void div_scale_fp32_single(
    GM_ADDR input, GM_ADDR output, uint32_t base, uint32_t extra, float reciprocal) {
    constexpr uint32_t groupSize = 64;
    uint32_t index = GetBlockIdx();
    uint32_t begin = (index * base + (index < extra ? index : extra)) * groupSize;
    uint32_t length = (base + (index < extra)) * groupSize;
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input) + begin);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + begin);
    LocalTensor<float> numerator(TPosition::VECIN, 0, tileSize);
    LocalTensor<float> result(TPosition::VECOUT, tileSize * sizeof(float), tileSize);
    DataCopy(numerator, source, length);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Muls(result, numerator, reciprocal, length);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(destination, result, length);
}

extern "C" __global__ __aicore__ void div_scale_fp32_wide(
    GM_ADDR input, GM_ADDR output, uint32_t count, float reciprocal) {
    constexpr uint32_t capacity = 8192;
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    LocalTensor<float> numerator(TPosition::VECIN, 0, capacity);
    LocalTensor<float> result(TPosition::VECOUT, capacity * sizeof(float), capacity);
    DataCopy(numerator, source, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Muls(result, numerator, reciprocal, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(destination, result, count);
}

extern "C" __global__ __aicore__ void div_scale_fp32(GM_ADDR input, GM_ADDR output,
                                                      int64_t count, float scalar) {
    Dense<float, Scale>(input, nullptr, output, count, scalar);
}

extern "C" __global__ __aicore__ void div_scale_bf16(GM_ADDR input, GM_ADDR output,
                                                      int64_t count, float scalar) {
    Dense<bfloat16_t, Scale>(input, nullptr, output, count, scalar);
}

extern "C" __global__ __aicore__ void div_identity(GM_ADDR input, GM_ADDR output,
                                                    int64_t count, int32_t bf16) {
    if (bf16) Dense<bfloat16_t, Identity>(input, nullptr, output, count, 1.0f);
    else Dense<float, Identity>(input, nullptr, output, count, 1.0f);
}

extern "C" __global__ __aicore__ void div_original(GM_ADDR input, GM_ADDR output,
                                                    int64_t count, float scalar, int32_t bf16) {
    if (bf16) Dense<bfloat16_t, Divide>(input, nullptr, output, count, scalar);
    else Dense<float, Divide>(input, nullptr, output, count, scalar);
}

extern "C" __global__ __aicore__ void div_mixed(GM_ADDR input, GM_ADDR rhs, GM_ADDR output,
                                                 int64_t count) {
    Dense<float, Mixed>(input, rhs, output, count, 0.0f);
}
