#include "kernel_operator.h"

using namespace AscendC;

template <typename Elem, int Mode>
__aicore__ inline void ProcessDiv(GM_ADDR input, GM_ADDR divisors, GM_ADDR output, uint32_t count, float scalar) {
    constexpr uint32_t tile = 2048;
    constexpr uint32_t alignment = 32 / sizeof(Elem);
    uint32_t groups = count / alignment;
    uint32_t first = groups * GetBlockIdx() / GetBlockNum() * alignment;
    uint32_t last = groups * (GetBlockIdx() + 1) / GetBlockNum() * alignment;
    GlobalTensor<Elem> src, dst;
    GlobalTensor<int64_t> den;
    src.SetGlobalBuffer((__gm__ Elem*)input);
    dst.SetGlobalBuffer((__gm__ Elem*)output);
    den.SetGlobalBuffer((__gm__ int64_t*)divisors);
    if constexpr (Mode == 0) {
        if (count > tile && count <= 3 * tile && last - first == tile) {
            constexpr uint32_t tileBytes = tile * sizeof(float);
            LocalTensor<float> values(TPosition::VECIN, 0, tile);
            LocalTensor<float> denom(TPosition::VECCALC, tileBytes, tile);
            LocalTensor<float> result(TPosition::VECOUT, 2 * tileBytes, tile);
            DataCopy(values, src[first], tile);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Duplicate(denom, scalar, tile);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Div(result, values, denom, tile);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(dst[first], result, tile);
            return;
        }
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueue;
    TQue<QuePosition::VECOUT, 1> outQueue;
    TBuf<QuePosition::VECCALC> scratch;
    pipe.InitBuffer(inQueue, 1, tile * sizeof(Elem));
    pipe.InitBuffer(outQueue, 1, tile * sizeof(Elem));
    pipe.InitBuffer(scratch, 2 * tile * sizeof(float));
    auto denom = scratch.Get<float>();
    auto wide = denom[tile];
    if constexpr (Mode != 2) Duplicate(denom, scalar, tile);
    for (uint32_t start = first; start < last; start += tile) {
        uint32_t size = last - start < tile ? last - start : tile;
        auto local = inQueue.AllocTensor<Elem>();
        DataCopy(local, src[start], size);
        inQueue.EnQue(local);
        auto values = inQueue.DeQue<Elem>();
        auto result = outQueue.AllocTensor<Elem>();
        if constexpr (Mode == 1) {
            Cast(wide, values, RoundMode::CAST_NONE, size);
            PipeBarrier<PIPE_V>();
            Div(wide, wide, denom, size);
            PipeBarrier<PIPE_V>();
            Cast(result, wide, RoundMode::CAST_RINT, size);
        } else {
            if constexpr (Mode == 2) {
                PipeBarrier<PIPE_ALL>();
                for (uint32_t index = 0; index < size; ++index) denom.SetValue(index, static_cast<float>(den.GetValue(start + index)));
                PipeBarrier<PIPE_ALL>();
            } else {
                PipeBarrier<PIPE_V>();
            }
            Div(result, values, denom, size);
        }
        outQueue.EnQue(result);
        inQueue.FreeTensor(values);
        auto ready = outQueue.DeQue<Elem>();
        DataCopy(dst[start], ready, size);
        outQueue.FreeTensor(ready);
    }
}

extern "C" __global__ __aicore__ void div_fp32(GM_ADDR src, GM_ADDR den, GM_ADDR dst, uint32_t count, float scalar) { ProcessDiv<float, 0>(src, den, dst, count, scalar); }
extern "C" __global__ __aicore__ void div_bf16(GM_ADDR src, GM_ADDR den, GM_ADDR dst, uint32_t count, float scalar) { ProcessDiv<bfloat16_t, 1>(src, den, dst, count, scalar); }
extern "C" __global__ __aicore__ void div_mixed(GM_ADDR src, GM_ADDR den, GM_ADDR dst, uint32_t count, float scalar) { ProcessDiv<float, 2>(src, den, dst, count, scalar); }

extern "C" void launch_div(void* stream, uint8_t* src, uint8_t* den, uint8_t* dst, uint32_t count, float scalar, uint32_t mode, uint32_t blocks) {
    if (mode == 0) {
        const uint32_t grid = count > 2048 && count <= 6144 ? (count + 2047) / 2048 : blocks;
        div_fp32<<<grid, nullptr, stream>>>(src, den, dst, count, scalar);
    }
    else if (mode == 1) div_bf16<<<blocks, nullptr, stream>>>(src, den, dst, count, scalar);
    else div_mixed<<<blocks, nullptr, stream>>>(src, den, dst, count, scalar);
}
