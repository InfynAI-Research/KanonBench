#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kVector = 64;
constexpr uint32_t kSingle = 16384;
constexpr uint32_t kTile = 8192;

__aicore__ inline void Load(LocalTensor<float> local, GlobalTensor<float> global, uint32_t count) {
    if ((count & 7) == 0 && (reinterpret_cast<uint64_t>(global.GetPhyAddr()) & 31) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
        DataCopyPad(local, global, params, padding);
    }
}

__aicore__ inline void Store(GlobalTensor<float> global, LocalTensor<float> local, uint32_t count) {
    if ((count & 7) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

template <uint32_t Capacity>
__aicore__ inline void Single(GlobalTensor<float> input, GlobalTensor<float> output, uint32_t count) {
    LocalTensor<float> source(TPosition::VECIN, 0, Capacity);
    LocalTensor<float> result(TPosition::VECOUT, Capacity * sizeof(float), Capacity);
    Load(source, input, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Exp(result, source, static_cast<int32_t>(count));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Store(output, result, count);
}

class StreamingExp {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;

public:
    __aicore__ inline void Run(GlobalTensor<float> input, GlobalTensor<float> output, int64_t count) {
        pipe.InitBuffer(inputs, 2, kTile * sizeof(float));
        pipe.InitBuffer(outputs, 2, kTile * sizeof(float));
        for (int64_t offset = 0; offset < count; offset += kTile) {
            uint32_t valid = count - offset < kTile ? count - offset : kTile;
            auto loaded = inputs.AllocTensor<float>();
            Load(loaded, input[offset], valid);
            inputs.EnQue(loaded);
            auto source = inputs.DeQue<float>();
            auto result = outputs.AllocTensor<float>();
            Exp(result, source, static_cast<int32_t>(valid));
            outputs.EnQue(result);
            inputs.FreeTensor(source);
            auto ready = outputs.DeQue<float>();
            Store(output[offset], ready, valid);
            outputs.FreeTensor(ready);
        }
    }
};
}

// Whole 32-byte transactions fitting a single FP32 repeat.
extern "C" __global__ __aicore__ void exp_lines(GM_ADDR input, GM_ADDR output, uint32_t lines, uint64_t lanes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    LocalTensor<float> tile(TPosition::VECIN, 0, kVector);
    LocalTensor<float> computed(TPosition::VECOUT, kVector * sizeof(float), kVector);
    const DataCopyParams transfer{1, static_cast<uint16_t>(lines), 0, 0};
    DataCopy(tile, src, transfer);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetMaskNorm();
    SetVectorMask<float>(0, uint64_t{0xff});
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    // Each repeat owns one complete 32-byte FP32 block.
    Exp<float, false>(computed, tile, MASK_PLACEHOLDER, static_cast<uint8_t>(lines),
                      UnaryRepeatParams{1, 1, 1, 1});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, computed, transfer);
}

extern "C" __global__ __aicore__ void exp_tiny(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> source, result;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), count);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), count);
    LocalTensor<float> loaded(TPosition::VECIN, 0, kVector);
    LocalTensor<float> computed(TPosition::VECOUT, kVector * sizeof(float), kVector);
    DataCopyExtParams copyParams{1, count * 4, 0, 0, 0};
    DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
    DataCopyPad(loaded, source, copyParams, padding);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const UnaryRepeatParams params{1, 1, 8, 8};
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<uint64_t>(count));
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Exp<float, false>(computed, loaded, MASK_PLACEHOLDER, 1, params);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(result, computed, copyParams);
    SetMaskNorm();
    ResetMask();
}

extern "C" __global__ __aicore__ void exp_dense_uniform_full(GM_ADDR input, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t start = GetBlockIdx() * kSingle;
    GlobalTensor<float> source, result;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input) + start, kSingle);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + start, kSingle);
    LocalTensor<float> loaded(TPosition::VECIN, 0, kSingle);
    LocalTensor<float> computed(TPosition::VECOUT, kSingle * sizeof(float) + 256, kSingle);
    DataCopy(loaded, source, 2048);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(loaded[2048], source[2048], 3072);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    const UnaryRepeatParams params{1, 1, 8, 8};
    SetMaskNorm();
    SetVectorMask<float>(0, ~uint64_t{0});
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Exp<float, false>(computed, loaded, MASK_PLACEHOLDER, 32, params);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(loaded[5120], source[5120], 3072);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(result, computed, 2048);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Exp<float, false>(computed[2048], loaded[2048], MASK_PLACEHOLDER, 48, params);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(loaded[8192], source[8192], 3072);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(result[2048], computed[2048], 3072);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    Exp<float, false>(computed[5120], loaded[5120], MASK_PLACEHOLDER, 48, params);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopy(loaded[11264], source[11264], 3072);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopy(result[5120], computed[5120], 3072);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
    Exp<float, false>(computed[8192], loaded[8192], MASK_PLACEHOLDER, 48, params);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopy(loaded[14336], source[14336], 2048);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopy(result[8192], computed[8192], 3072);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
    Exp<float, false>(computed[11264], loaded[11264], MASK_PLACEHOLDER, 48, params);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
    DataCopy(result[11264], computed[11264], 3072);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    Exp<float, false>(computed[14336], loaded[14336], MASK_PLACEHOLDER, 32, params);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
    DataCopy(result[14336], computed[14336], 2048);
}

extern "C" __global__ __aicore__ void exp_dense_uniform(GM_ADDR input, GM_ADDR output, uint32_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t length = repeats * kVector;
    const uint32_t start = GetBlockIdx() * length;
    GlobalTensor<float> source, result;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input) + start, length);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + start, length);
    LocalTensor<float> loaded(TPosition::VECIN, 0, kSingle);
    LocalTensor<float> computed(TPosition::VECOUT, kSingle * sizeof(float), kSingle);
    const uint64_t mask = 64;
    const UnaryRepeatParams params{1, 1, 8, 8};
    if (repeats > 128) {
        const uint32_t first = repeats / 2;
        const uint32_t second = repeats - first;
        const uint32_t offset = first * kVector;
        DataCopy(loaded, source, offset);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(loaded[offset], source[offset], second * kVector);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        SetMaskNorm();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Exp(computed, loaded, mask, static_cast<uint8_t>(first), params);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Exp(computed[offset], loaded[offset], mask, static_cast<uint8_t>(second), params);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(result, computed, offset);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(result[offset], computed[offset], second * kVector);
        return;
    }
    DataCopy(loaded, source, length);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetMaskNorm();
    Exp(computed, loaded, mask, static_cast<uint8_t>(repeats), params);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(result, computed, length);
}

extern "C" __global__ __aicore__ void exp_dense_aligned(GM_ADDR input, GM_ADDR output,
                                                     uint32_t quotient, uint32_t remainder) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    const uint32_t start = (block * quotient + (block < remainder ? block : remainder)) * kVector;
    const uint32_t length = (quotient + (block < remainder)) * kVector;
    GlobalTensor<float> source, result;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input) + start, length);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + start, length);
    LocalTensor<float> loaded(TPosition::VECIN, 0, kSingle);
    LocalTensor<float> computed(TPosition::VECOUT, kSingle * sizeof(float), kSingle);
    DataCopy(loaded, source, length);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint32_t repeats = length / kVector;
    const uint64_t mask = 64;
    const UnaryRepeatParams params{1, 1, 8, 8};
    SetMaskNorm();
    if (repeats == 256) {
        Exp(computed, loaded, mask, 255, params);
        Exp(computed[255 * kVector], loaded[255 * kVector], mask, 1, params);
    } else {
        Exp(computed, loaded, mask, static_cast<uint8_t>(repeats), params);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(result, computed, length);
}

extern "C" __global__ __aicore__ void exp_dense(GM_ADDR input, GM_ADDR output, int64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t units = (count - 1) / kVector + 1;
    const int64_t blocks = GetBlockNum();
    const int64_t block = GetBlockIdx();
    const int64_t quotient = units / blocks;
    const int64_t remainder = units % blocks;
    const int64_t start = (block * quotient + (block < remainder ? block : remainder)) * kVector;
    const int64_t length = block + 1 == blocks ? count - start : (quotient + (block < remainder)) * kVector;
    GlobalTensor<float> source, result;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input) + start, length);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + start, length);
    if (length <= kSingle) {
        Single<kSingle>(source, result, length);
    } else {
        StreamingExp pipeline;
        pipeline.Run(source, result, length);
    }
}
