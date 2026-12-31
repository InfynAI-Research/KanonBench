#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t TILE_BYTES = 16384;

__aicore__ inline void LoadBytes(LocalTensor<uint8_t> dst, GlobalTensor<uint8_t> src,
                                 uint32_t count, bool aligned) {
    if (aligned && (count & 31) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, count, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
        DataCopyPad(dst, src, params, padding);
    }
}

__aicore__ inline void StoreBytes(GlobalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                  uint32_t count, bool aligned) {
    if (aligned && (count & 31) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, count, 0, 0, 0};
        DataCopyPad(dst, src, params);
    }
}

__aicore__ inline void InvertBytes(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> src,
                                   LocalTensor<half> scratch, uint32_t count) {
    Cast(scratch, src, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Mins(scratch, scratch, static_cast<half>(1), count);
    PipeBarrier<PIPE_V>();
    Muls(scratch, scratch, static_cast<half>(-1), count);
    PipeBarrier<PIPE_V>();
    Adds(scratch, scratch, static_cast<half>(1), count);
    PipeBarrier<PIPE_V>();
    Cast(dst, scratch, RoundMode::CAST_NONE, count);
}


// The counter holds the number of live bytes. All four vector
// instructions use the same active lanes.
__aicore__ inline void invert_counted(GM_ADDR input, GM_ADDR output, uint32_t length) {
    constexpr uint32_t cap = TILE_BYTES;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(input, length);
    dst.SetGlobalBuffer(output, length);
    LocalTensor<uint8_t> raw(TPosition::VECIN, 0, cap);
    LocalTensor<uint8_t> result(TPosition::VECOUT, cap + 32, cap);
    LocalTensor<half> values(TPosition::VECCALC, 2 * cap + 64, cap);
    LocalTensor<half> ones(TPosition::VECCALC, 4 * cap + 96, cap);
    LocalTensor<half> inverse(TPosition::VECCALC, 6 * cap + 128, cap);
    const DataCopyExtParams bytes{1, length, 0, 0, 0};
    DataCopyPad(raw, src, bytes, DataCopyPadExtParams<uint8_t>{});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Prepare the scalar broadcast while MTE2 reads the source.
    SetMaskCount();
    SetVectorMask<half, MaskMode::COUNTER>(length);
    Duplicate<half, false>(ones, static_cast<half>(1), MASK_PLACEHOLDER, 1, 1, 8);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast<half, uint8_t, false>(values, raw, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1,
                              UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
    // Every uint8_t fits exactly in half. Any nonzero representation is true.
    SubRelu<half, false>(inverse, ones, values, MASK_PLACEHOLDER, 1,
                         BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    Cast<uint8_t, half, false>(result, inverse, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1,
                              UnaryRepeatParams{1, 1, 4, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    SetMaskNorm();
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(dst, result, bytes);
}

// The host checks full DMA lines and the tile capacity.
extern "C" __global__ __aicore__ void bool_lines(GM_ADDR input, GM_ADDR output, uint32_t lines) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t length = lines * 32u;
    constexpr uint32_t rawBytes = TILE_BYTES;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(input, length);
    dst.SetGlobalBuffer(output, length);
    LocalTensor<uint8_t> raw(TPosition::VECIN, 0, rawBytes);
    LocalTensor<uint8_t> result(TPosition::VECOUT, rawBytes, TILE_BYTES);
    LocalTensor<half> values(TPosition::VECCALC, 2 * rawBytes, TILE_BYTES);
    LocalTensor<uint64_t> block(TPosition::VECCALC, 4 * rawBytes, 4);
    const DataCopyParams chunks{1, static_cast<uint16_t>(lines), 0, 0};
    DataCopy(raw, src, chunks);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    constexpr uint64_t fourOnes = 0x3c003c003c003c00ULL;
    block.SetValue(0, fourOnes);
    block.SetValue(1, fourOnes);
    block.SetValue(2, fourOnes);
    block.SetValue(3, fourOnes);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    SetMaskCount();
    SetVectorMask<half, MaskMode::COUNTER>(length);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast<half, uint8_t, false>(values, raw, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1,
                              UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    auto ones = block.ReinterpretCast<half>();
    auto signedResult = result.ReinterpretCast<int8_t>();
    SubReluCast<int8_t, half, false>(signedResult, ones, values, MASK_PLACEHOLDER, 1,
                                     BinaryRepeatParams{1, 0, 1, 4, 0, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    SetMaskNorm();
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, result, chunks);
}

extern "C" __global__ __aicore__ void bool_counted(GM_ADDR input, GM_ADDR output, uint32_t length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // The input DMA prepends sixteen one bytes. Once widened, they
    // occupy one complete half block irrespective of the input length.
    constexpr uint32_t prefix = 16;
    constexpr uint32_t pitch = TILE_BYTES + 32;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(input, length);
    dst.SetGlobalBuffer(output, length);
    LocalTensor<uint8_t> raw(TPosition::VECIN, 0, pitch);
    LocalTensor<uint8_t> result(TPosition::VECOUT, pitch, TILE_BYTES);
    LocalTensor<half> values(TPosition::VECCALC, 2 * pitch, TILE_BYTES + prefix);
    const DataCopyExtParams bytes{1, length, 0, 0, 0};
    const DataCopyPadExtParams<uint8_t> padding{true, prefix, 0, 1};
    DataCopyPad(raw, src, bytes, padding);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetMaskCount();
    SetVectorMask<half, MaskMode::COUNTER>(length + prefix);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast<half, uint8_t, false>(values, raw, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1,
                              UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
    SetVectorMask<half, MaskMode::COUNTER>(length);
    auto signedResult = result.ReinterpretCast<int8_t>();
    auto data = values[prefix];
    // max(1 - x, 0) is exact for all 256 representations of a bool byte.
    SubReluCast<int8_t, half, false>(signedResult, values, data, MASK_PLACEHOLDER, 1,
                                     BinaryRepeatParams{1, 0, 1, 4, 0, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    SetMaskNorm();
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(dst, result, bytes);
}

__aicore__ inline void StreamTiles(GM_ADDR input, GM_ADDR output, uint64_t length, bool aligned) {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    TBuf<QuePosition::VECCALC> temp;
    pipe.InitBuffer(inQueue, 2, TILE_BYTES);
    pipe.InitBuffer(outQueue, 2, TILE_BYTES);
    pipe.InitBuffer(temp, TILE_BYTES * sizeof(half));
    auto scratch = temp.Get<half>();
    GlobalTensor<uint8_t> src;
    GlobalTensor<uint8_t> dst;
    src.SetGlobalBuffer(input);
    dst.SetGlobalBuffer(output);
    for (uint64_t offset = 0; offset < length; offset += TILE_BYTES) {
        uint32_t count = length - offset < TILE_BYTES ? length - offset : TILE_BYTES;
        auto incoming = inQueue.AllocTensor<uint8_t>();
        LoadBytes(incoming, src[offset], count, aligned);
        inQueue.EnQue(incoming);
        auto inLocal = inQueue.DeQue<uint8_t>();
        auto outLocal = outQueue.AllocTensor<uint8_t>();
        InvertBytes(outLocal, inLocal, scratch, count);
        PipeBarrier<PIPE_V>();
        inQueue.FreeTensor(inLocal);
        outQueue.EnQue(outLocal);
        auto outgoing = outQueue.DeQue<uint8_t>();
        StoreBytes(dst[offset], outgoing, count, aligned);
        outQueue.FreeTensor(outgoing);
    }
}

extern "C" __global__ __aicore__ void bool_stream(GM_ADDR input, GM_ADDR output,
                                                 uint64_t count, uint32_t aligned) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint64_t core = GetBlockIdx();
    uint64_t cores = GetBlockNum();
    uint64_t units = count / 256;
    uint64_t base = units / cores;
    uint64_t extra = units % cores;
    uint64_t offset = (core * base + (core < extra ? core : extra)) * 256;
    uint64_t length = (base + (core < extra)) * 256;
    if (core + 1 == cores) length += count % 256;
    if (length <= TILE_BYTES) {
        invert_counted(input + offset, output + offset, static_cast<uint32_t>(length));
    } else {
        StreamTiles(input + offset, output + offset, length, aligned);
    }
}

// Add 127 only to the low seven bits of each byte. Their sum is at
// most 254, so there is no carry into any neighboring byte. Its top
// bit or the original top bit detects every nonzero representation.
template<typename T>
__aicore__ inline void invert_word(GM_ADDR input, GM_ADDR output) {
    const T raw = AscendC::ReadGmBypassDCache<T>(reinterpret_cast<__gm__ T*>(input));
    constexpr uint64_t low = 0x7f7f7f7f7f7f7f7fULL;
    constexpr uint64_t one = 0x0101010101010101ULL;
    const uint64_t mark = ((uint64_t(raw) & low) + low) | uint64_t(raw);
    const T result = static_cast<T>((~mark >> 7) & one);
    LocalTensor<T> local(TPosition::VECOUT, 0, 32 / sizeof(T));
    local.SetValue(0, result);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    GlobalTensor<uint8_t> target;
    target.SetGlobalBuffer(output, sizeof(T));
    const DataCopyExtParams bytes{1, sizeof(T), 0, 0, 0};
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(target, local.template ReinterpretCast<uint8_t>(), bytes);
}

extern "C" __global__ __aicore__ void bool_word(GM_ADDR input, GM_ADDR output, uint32_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (bytes == sizeof(uint64_t)) {
        invert_word<uint64_t>(input, output);
    } else if (bytes == sizeof(uint32_t)) {
        invert_word<uint32_t>(input, output);
    } else if (bytes == sizeof(uint16_t)) {
        invert_word<uint16_t>(input, output);
    } else {
        invert_word<uint8_t>(input, output);
    }
}
