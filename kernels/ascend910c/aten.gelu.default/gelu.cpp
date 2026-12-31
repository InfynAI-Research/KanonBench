#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline LocalTensor<bfloat16_t> compute_tile(LocalTensor<float> value, LocalTensor<float> factor, LocalTensor<bfloat16_t> incoming, TQue<QuePosition::VECIN, 1>& inQueue, TQue<QuePosition::VECOUT, 1>& outQueue, uint32_t count) {
    Cast(value, incoming, RoundMode::CAST_NONE, count);
    inQueue.FreeTensor(incoming);
    constexpr float linear = -1.5957691216f;
    constexpr float cubic = linear * 0.044715f;
    Mul(factor, value, value, count);
    Muls(factor, factor, cubic, count);
    Adds(factor, factor, linear, count);
    Mul(factor, factor, value, count);
    Mins(factor, factor, 87.0f, count);
    Exp(factor, factor, count);
    Adds(factor, factor, 1.0f, count);
    Div(value, value, factor, count);
    auto outgoing = outQueue.AllocTensor<bfloat16_t>();
    Cast(outgoing, value, RoundMode::CAST_RINT, count);
    return outgoing;
}

extern "C" __global__ __aicore__ void pitched_gelu(GM_ADDR input, GM_ADDR output, uint32_t total, uint32_t span, uint32_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<bfloat16_t> source, dest;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueue;
    TQue<QuePosition::VECOUT, 1> outQueue;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(inQueue, 1, span * 2);
    pipe.InitBuffer(outQueue, 1, span * 2);
    pipe.InitBuffer(work, span * 8);
    auto value = work.Get<float>();
    auto factor = value[span];
    for (uint32_t tile = GetBlockIdx(); uint64_t(tile) * span < total; tile += GetBlockNum()) {
        uint32_t count = total - tile * span;
        if (count > span) count = span;
        auto incoming = inQueue.AllocTensor<bfloat16_t>();
        const DataCopyExtParams bytes{1, count * 2u, 0, 0, 0};
        DataCopyPad(incoming, source[tile * pitch], bytes, DataCopyPadExtParams<bfloat16_t>{});
        inQueue.EnQue(incoming);
        incoming = inQueue.DeQue<bfloat16_t>();
        auto outgoing = compute_tile(value, factor, incoming, inQueue, outQueue, count);
        outQueue.EnQue(outgoing);
        outgoing = outQueue.DeQue<bfloat16_t>();
        DataCopyPad(dest[tile * span], outgoing, bytes);
        outQueue.FreeTensor(outgoing);
    }
}

__aicore__ inline void run_single_tile(GM_ADDR input, GM_ADDR output, uint32_t span, uint32_t srcOffset, uint32_t dstOffset) {
    constexpr uint32_t capacity = 4096;
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer((__gm__ bfloat16_t*)input + srcOffset, span);
    dst.SetGlobalBuffer((__gm__ bfloat16_t*)output + dstOffset, span);
    constexpr uint32_t squareOffset = 4 * capacity + 256;
    constexpr uint32_t gateOffset = 8 * capacity + 640;
    LocalTensor<bfloat16_t> raw(TPosition::VECIN, squareOffset, capacity);
    LocalTensor<float> value(TPosition::VECCALC, 0, capacity);
    LocalTensor<float> square(TPosition::VECCALC, squareOffset, capacity);
    LocalTensor<float> gate(TPosition::VECCALC, gateOffset, capacity);
    LocalTensor<bfloat16_t> packed(TPosition::VECOUT, 0, capacity);
    DataCopy(raw,src,span);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    constexpr uint8_t repeats = 1;
    UnaryRepeatParams unary{1,1,8,8};
    BinaryRepeatParams binary{1,1,1,8,8,8};
    constexpr float scale = -1.5957691216f;
    constexpr uint64_t mask = MASK_PLACEHOLDER;
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(0, span);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast<float,bfloat16_t,false>(value,raw,RoundMode::CAST_NONE,mask,repeats,{1,1,8,4});
    PipeBarrier<PIPE_V>();
    Mul<float,false>(square,value,value,mask,repeats,binary);
    PipeBarrier<PIPE_V>();
    Muls<float,false>(gate,square,scale*0.044715f,mask,repeats,unary);
    PipeBarrier<PIPE_V>();
    Adds<float,false>(square,gate,scale,mask,repeats,unary);
    PipeBarrier<PIPE_V>();
    Mul<float,false>(gate,square,value,mask,repeats,binary);
    PipeBarrier<PIPE_V>();
    Exp<float,false>(square,gate,mask,repeats,unary);
    PipeBarrier<PIPE_V>();
    Adds<float,false>(gate,square,1.0f,mask,repeats,unary);
    PipeBarrier<PIPE_V>();
    Div<float,false>(square,value,gate,mask,repeats,binary);
    PipeBarrier<PIPE_V>();
    Cast<bfloat16_t,float,false>(packed,square,RoundMode::CAST_RINT,mask,repeats,{1,1,4,8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    SetMaskNorm();
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst,packed,span);
}

extern "C" __global__ __aicore__ void single_tile_gelu(GM_ADDR input, GM_ADDR output, uint32_t span, uint32_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    run_single_tile(input, output, span, block * pitch, block * span);
}

extern "C" __global__ __aicore__ void dense_vector_gelu(GM_ADDR input, GM_ADDR output, uint32_t total, uint32_t tile) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t offset = GetBlockIdx() * tile;
    const uint32_t remaining = total - offset;
    run_single_tile(input, output, remaining < tile ? remaining : tile, offset, offset);
}

extern "C" __global__ __aicore__ void row_activation(GM_ADDR input, GM_ADDR output, uint32_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 8192;
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    const uint32_t groups = total / 16;
    const uint32_t base = (uint64_t(groups) * block / blocks) * 16;
    const uint32_t end = (uint64_t(groups) * (block + 1) / blocks) * 16;
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer((__gm__ bfloat16_t*)input + base);
    dst.SetGlobalBuffer((__gm__ bfloat16_t*)output + base);
    TPipe pipe;
    TQue<QuePosition::VECIN,2> inQueue;
    TQue<QuePosition::VECOUT,2> outQueue;
    TBuf<QuePosition::VECCALC> scratch;
    const uint32_t capacity = end - base < tile ? end - base : tile;
    pipe.InitBuffer(inQueue,2,capacity*2);
    pipe.InitBuffer(outQueue,2,capacity*2);
    pipe.InitBuffer(scratch,capacity*8);
    auto value = scratch.Get<float>();
    auto gate = value[capacity];
    auto first = inQueue.AllocTensor<bfloat16_t>();
    DataCopy(first, src, capacity);
    inQueue.EnQue(first);
    for (uint32_t offset = 0; offset < end-base; offset += tile) {
        uint32_t count = end-base-offset < tile ? end-base-offset : tile;
        if (end-base-offset > tile) {
            uint32_t remaining = end-base-offset-tile;
            auto next = inQueue.AllocTensor<bfloat16_t>();
            DataCopy(next, src[offset+tile], remaining < tile ? remaining : tile);
            inQueue.EnQue(next);
        }
        auto raw = inQueue.DeQue<bfloat16_t>();
        Cast(value,raw,RoundMode::CAST_NONE,count);
        inQueue.FreeTensor(raw);
        Mul(gate,value,value,count);
        constexpr float scale = -1.5957691216f;
        Muls(gate,gate,scale * 0.044715f,count);
        Adds(gate,gate,scale,count);
        Mul(gate,gate,value,count);
        Mins(gate,gate,87.0f,count);
        Exp(gate,gate,count);
        Adds(gate,gate,1.0f,count);
        Div(gate,value,gate,count);
        auto result = outQueue.AllocTensor<bfloat16_t>();
        Cast(result,gate,RoundMode::CAST_RINT,count);
        outQueue.EnQue(result);
        result = outQueue.DeQue<bfloat16_t>();
        DataCopy(dst[offset],result,count);
        outQueue.FreeTensor(result);
    }
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_pitched_gelu(uint8_t* input, uint8_t* output, void* stream, uint32_t total, uint32_t span, uint32_t pitch, uint32_t blocks) {
    if (span % 64 == 0 && span <= 4096 && pitch % 16 == 0 &&
        uint64_t(blocks) * span == total &&
        !((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 31)) {
        if (pitch == span && blocks < 14 && span > 512) {
            const uint32_t requested = (total + 511) / 512;
            const uint32_t budget = requested < 14 ? requested : 14;
            const uint32_t tile = ((total / 64 + budget - 1) / budget) * 64;
            if (tile < span) {
                const uint32_t active = (total + tile - 1) / tile;
                dense_vector_gelu<<<active, nullptr, stream>>>(input, output, total, tile);
                return;
            }
        }
        single_tile_gelu<<<blocks, nullptr, stream>>>(input, output, span, pitch);
        return;
    }
    if (pitch == span && total % 16 == 0 && total / 16 >= blocks && total >= 8192 &&
        !((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 31)) {
        row_activation<<<blocks,nullptr,stream>>>(input,output,total);
        return;
    }
    pitched_gelu<<<blocks, nullptr, stream>>>(input, output, total, span, pitch);
}
#endif
