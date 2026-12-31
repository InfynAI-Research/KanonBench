#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void cast_equal(GM_ADDR source, GM_ADDR target, uint32_t count,
    uint32_t inputBlocks, uint32_t outputBlocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    InitSocState();
    const uint32_t offset = GetBlockIdx() * count;
    GlobalTensor<float> input;
    GlobalTensor<bfloat16_t> output;
    input.SetGlobalBuffer((__gm__ float*)source + offset, count);
    output.SetGlobalBuffer((__gm__ bfloat16_t*)target + offset, count);
    LocalTensor<float> src(TPosition::VECIN, 0, count);
    LocalTensor<bfloat16_t> dst(TPosition::VECOUT, count * sizeof(float), count);
    DataCopy(src, input, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(dst, src, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output, dst, count);
}

extern "C" __global__ __aicore__ void cast_single(GM_ADDR source, GM_ADDR target, uint32_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    InitSocState();
    constexpr uint32_t capacity = 4096;
    GlobalTensor<float> input;
    GlobalTensor<bfloat16_t> output;
    input.SetGlobalBuffer((__gm__ float*)source);
    output.SetGlobalBuffer((__gm__ bfloat16_t*)target);
    LocalTensor<float> src(TPosition::VECIN, 0, capacity);
    LocalTensor<bfloat16_t> dst(TPosition::VECOUT, capacity * sizeof(float), capacity);
    const DataCopyParams load{1, static_cast<uint16_t>(repeats << 8), 0, 0};
    DataCopyPad(src, input, load, DataCopyPadParams{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const DataCopyParams save{1, static_cast<uint16_t>(repeats << 7), 0, 0};
    const UnaryRepeatParams steps{1, 1, 4, 8};
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(dst, src, RoundMode::CAST_RINT, static_cast<uint64_t>(64),
         static_cast<uint8_t>(repeats), steps);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(output, dst, save);
}

extern "C" __global__ __aicore__ void cast_once(GM_ADDR source, GM_ADDR target, uint32_t size, uint32_t chunk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t offset = GetBlockIdx() * chunk;
    uint32_t count = size - offset < chunk ? size - offset : chunk;
    GlobalTensor<float> input;
    GlobalTensor<bfloat16_t> output;
    input.SetGlobalBuffer((__gm__ float*)source + offset);
    output.SetGlobalBuffer((__gm__ bfloat16_t*)target + offset);
    LocalTensor<float> src(TPosition::VECIN, 0, chunk);
    LocalTensor<bfloat16_t> dst(TPosition::VECOUT, chunk * sizeof(float), chunk);
    DataCopy(src, input, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(dst, src, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output, dst, count);
}

extern "C" __global__ __aicore__ void cast_stream(GM_ADDR source, GM_ADDR target, int64_t size) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 8192;
    int64_t units = (size + 63) / 64;
    int64_t core = GetBlockIdx();
    int64_t start = units * core / GetBlockNum() * 64;
    int64_t end = units * (core + 1) / GetBlockNum() * 64;
    if (end > size) end = size;
    GlobalTensor<float> input;
    GlobalTensor<bfloat16_t> output;
    input.SetGlobalBuffer((__gm__ float*)source);
    output.SetGlobalBuffer((__gm__ bfloat16_t*)target);
    TPipe pipe;
    TQue<TPosition::VECIN, 2> reads;
    TQue<TPosition::VECOUT, 2> writes;
    pipe.InitBuffer(reads, 2, tile * sizeof(float));
    pipe.InitBuffer(writes, 2, tile * sizeof(bfloat16_t));
    for (int64_t pos = start; pos < end; pos += tile) {
        uint32_t count = end - pos < tile ? end - pos : tile;
        auto buffer = reads.AllocTensor<float>();
        if (!(count % 8) && !((uint64_t)source % 32)) {
            DataCopy(buffer, input[pos], count);
        } else {
            DataCopyExtParams bytes{1, count * 4, 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(buffer, input[pos], bytes, pad);
        }
        reads.EnQue(buffer);
        auto src = reads.DeQue<float>();
        auto dst = writes.AllocTensor<bfloat16_t>();
        Cast(dst, src, RoundMode::CAST_RINT, count);
        writes.EnQue(dst);
        reads.FreeTensor(src);
        auto result = writes.DeQue<bfloat16_t>();
        if (!(count % 16) && !((uint64_t)target % 32)) {
            DataCopy(output[pos], result, count);
        } else {
            DataCopyExtParams bytes{1, count * 2, 0, 0, 0};
            DataCopyPad(output[pos], result, bytes);
        }
        writes.FreeTensor(result);
    }
}

// DMA byte counts, including both tails, are computed by the host.
// No per-invocation alignment test or extra core arithmetic on the single
// vector-core path. Convert the last, potentially partial vector by length.
template<bool multiple>
__aicore__ inline void cast_bytes(GM_ADDR source, GM_ADDR target,
                                 uint32_t inputBytes, uint32_t outputBytes, uint32_t count) {
    constexpr uint32_t capacity = 16384;
    const uint32_t core = multiple ? GetBlockIdx() : 0;
    GlobalTensor<float> in;
    GlobalTensor<bfloat16_t> out;
    in.SetGlobalBuffer((__gm__ float*)(source + core * inputBytes), count);
    out.SetGlobalBuffer((__gm__ bfloat16_t*)(target + core * outputBytes), count);
    LocalTensor<float> x(TPosition::VECIN, 0, capacity);
    LocalTensor<bfloat16_t> y(TPosition::VECOUT, capacity * sizeof(float), capacity);
    DataCopyPad(x, in, DataCopyExtParams{1, inputBytes, 0, 0, 0}, DataCopyPadExtParams<float>{});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(y, x, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(out, y, DataCopyExtParams{1, outputBytes, 0, 0, 0});
}

extern "C" __global__ __aicore__ void cast_row(GM_ADDR source, GM_ADDR target, uint32_t inBytes,
                                              uint32_t outBytes, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    cast_bytes<false>(source, target, inBytes, outBytes, count);
}

extern "C" __global__ __aicore__ void cast_rows(GM_ADDR source, GM_ADDR target, uint32_t inBytes,
                                               uint32_t outBytes, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    cast_bytes<true>(source, target, inBytes, outBytes, count);
}
