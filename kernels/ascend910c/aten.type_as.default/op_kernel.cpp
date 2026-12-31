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
    constexpr uint32_t lanes = 64;
    const uint32_t count = repeats * lanes;
    GlobalTensor<float> input;
    GlobalTensor<bfloat16_t> output;
    input.SetGlobalBuffer((__gm__ float*)source, count);
    output.SetGlobalBuffer((__gm__ bfloat16_t*)target, count);
    LocalTensor<float> src(TPosition::VECIN, 0, capacity);
    LocalTensor<bfloat16_t> dst(TPosition::VECOUT, capacity * sizeof(float), capacity);
    DataCopy(src, input, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(dst, src, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output, dst, count);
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

// Load the only length argument in the units required by MTE2.
// Conversion and store sizes follow exactly from FP32 and BF16 widths.
template<bool team>
__aicore__ inline void cast_bytes(GM_ADDR source, GM_ADDR target, uint32_t bytes) {
    constexpr uint32_t cap = 16384;
    const uint32_t start = team ? uint32_t(GetBlockIdx()) * bytes : 0u;
    GlobalTensor<float> input;
    input.SetGlobalBuffer((__gm__ float*)(source + start));
    LocalTensor<float> x(TPosition::VECIN, 0, cap);
    DataCopyPad(x, input, DataCopyExtParams{1, bytes, 0, 0, 0}, DataCopyPadExtParams<float>{});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer((__gm__ bfloat16_t*)(target + (start >> 1)));
    LocalTensor<bfloat16_t> y(TPosition::VECOUT, cap * sizeof(float), cap);
    const uint32_t elements = bytes >> 2;
    const DataCopyExtParams store{1, bytes >> 1, 0, 0, 0};
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(y, x, RoundMode::CAST_RINT, elements);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(output, y, store);
}

extern "C" __global__ __aicore__ void cast_row(GM_ADDR source, GM_ADDR target, uint32_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    cast_bytes<false>(source, target, bytes);
}

extern "C" __global__ __aicore__ void cast_rows(GM_ADDR source, GM_ADDR target, uint32_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    cast_bytes<true>(source, target, bytes);
}

// The published single-length converter takes bytes of FP32 input.
// A 256-byte BF16 half line therefore corresponds to 512 FP32 bytes.
extern "C" __global__ __aicore__ void even_output(GM_ADDR source, GM_ADDR target, uint32_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t core = GetBlockIdx();
    const uint32_t delta = (core & 1u) * 512u;
    const uint32_t start = core * bytes + delta;
    const uint32_t length = bytes + 512u - 2u * delta;
    cast_bytes<false>(source + start, target + (start >> 1), length);
}
