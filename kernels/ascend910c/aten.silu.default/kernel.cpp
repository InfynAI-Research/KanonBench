#include "kernel_operator.h"
using namespace AscendC;

// One complete tile per vector core. No queue setup or cyclic reuse.
template<class T>
__aicore__ inline void dense_tile(GM_ADDR source, GM_ADDR dest, uint32_t n) {
    constexpr uint32_t cap = 8192;
    constexpr bool bf = sizeof(T)==2;
    GlobalTensor<T> x, y;
    x.SetGlobalBuffer((__gm__ T*)source,n);
    y.SetGlobalBuffer((__gm__ T*)dest,n);
    LocalTensor<T> raw(TPosition::VECIN,0,cap);
    LocalTensor<T> out(TPosition::VECOUT,cap*12+768,cap);
    LocalTensor<float> widened(TPosition::VECCALC,cap*4+256,cap);
    LocalTensor<float> gate(TPosition::VECCALC,cap*8+512,cap);
    const DataCopyExtParams bytes{1, uint32_t(n*sizeof(T)),0,0,0};
    DataCopyPad(raw,x,bytes,DataCopyPadExtParams<T>{});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(0, n);
    constexpr uint64_t mask=MASK_PLACEHOLDER;
    const UnaryRepeatParams unary{1,1,8,8};
    const BinaryRepeatParams binary{1,1,1,8,8,8};
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (bf) {
        Cast<float,bfloat16_t,false>(widened,raw,RoundMode::CAST_NONE,mask,1,{1,1,8,4});
        PipeBarrier<PIPE_V>();
    }
    auto value=bf ? widened : raw.template ReinterpretCast<float>();
    Muls<float,false>(gate,value,-1.0f,mask,1,unary);
    PipeBarrier<PIPE_V>();
    Exp<float,false>(gate,gate,mask,1,unary);
    PipeBarrier<PIPE_V>();
    Adds<float,false>(gate,gate,1.0f,mask,1,unary);
    PipeBarrier<PIPE_V>();
    if constexpr (bf) {
        Div<float,false>(widened,widened,gate,mask,1,binary);
        PipeBarrier<PIPE_V>();
        Cast<bfloat16_t,float,false>(out,widened,RoundMode::CAST_RINT,mask,1,{1,1,4,8});
    } else {
        Div<float,false>(out,value,gate,mask,1,binary);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    SetMaskNorm();
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y,out,bytes);
}

template<class Elem, bool Paired>
__aicore__ inline void transform(GM_ADDR source, GM_ADDR result, uint64_t total, uint32_t tile, uint32_t width, uint32_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if constexpr (!Paired) {
        const uint64_t base=uint64_t(GetBlockIdx())*tile;
        if (!width && total<=uint64_t(GetBlockNum())*tile) {
            if (base<total) {
                const uint32_t n=total-base<tile ? total-base : tile;
                dense_tile<Elem>(source+base*sizeof(Elem),result+base*sizeof(Elem),n);
            }
            return;
        }
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> incoming;
    TQue<QuePosition::VECOUT, 1> outgoing;
    TBuf<QuePosition::VECCALC> scratch;
    pipe.InitBuffer(incoming, 1, tile * sizeof(Elem) * (Paired ? 2 : 1));
    pipe.InitBuffer(outgoing, 1, tile * sizeof(Elem));
    pipe.InitBuffer(scratch, tile * 12);
    auto values = scratch.Get<float>();
    auto denom = values[tile];
    auto packed = values[2 * tile].template ReinterpretCast<Elem>();
    GlobalTensor<Elem> input, output;
    input.SetGlobalBuffer((__gm__ Elem*)source);
    output.SetGlobalBuffer((__gm__ Elem*)result);
    for (uint64_t start = uint64_t(GetBlockIdx()) * tile; start < total; start += uint64_t(GetBlockNum()) * tile) {
        uint32_t length = total - start < tile ? uint32_t(total - start) : tile;
        auto raw = incoming.template AllocTensor<Elem>();
        if constexpr (Paired) {
            // A lane pair contributes its first element. Never read the last gap.
            const uint32_t span = 2 * length - 1;
            if (length % 64) {
                // GatherMask reads a full final repeat even on a short tail.
                auto u = raw.template ReinterpretCast<uint16_t>();
                Duplicate(u[(span / 128) * 128], uint16_t(0), 128);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            }
            DataCopyExtParams params{1, uint32_t(span * sizeof(Elem)), 0, 0, 0};
            DataCopyPad(raw, input[2 * start], params, DataCopyPadExtParams<Elem>{true, 0, 1, (Elem)0});
        } else {
            uint64_t offset = width ? start / width * pitch + start % width : start;
            const DataCopyExtParams bytes{1, uint32_t(length * sizeof(Elem)), 0, 0, 0};
            DataCopyPad(raw, input[offset], bytes, DataCopyPadExtParams<Elem>{false, 0, 0, 0});
        }
        incoming.EnQue(raw);
        raw = incoming.template DeQue<Elem>();
        auto dst = outgoing.template AllocTensor<Elem>();
        if constexpr (Paired) {
            uint64_t count = 0;
            auto compact = packed;
            GatherMask(compact.template ReinterpretCast<uint16_t>(), raw.template ReinterpretCast<uint16_t>(), uint8_t(1), false, 0, {1, uint16_t((length + 63) / 64), 8, 0}, count);
            PipeBarrier<PIPE_V>();
        }
        {
            if constexpr (sizeof(Elem) == 2) {
                Cast(values, Paired ? packed : raw, RoundMode::CAST_NONE, length);
                PipeBarrier<PIPE_V>();
            }
            auto numerator = sizeof(Elem) == 2 ? values : raw.template ReinterpretCast<float>();
            Muls(denom, numerator, -1.0f, length);
            PipeBarrier<PIPE_V>();
            Exp(denom, denom, length);
            PipeBarrier<PIPE_V>();
            Adds(denom, denom, 1.0f, length);
            PipeBarrier<PIPE_V>();
            if constexpr (sizeof(Elem) == 2) {
                Div(values, numerator, denom, length);
                PipeBarrier<PIPE_V>();
                Cast(dst, values, RoundMode::CAST_RINT, length);
            } else {
                Div(dst, numerator, denom, length);
            }
        }
        PipeBarrier<PIPE_V>();
        incoming.FreeTensor(raw);
        outgoing.EnQue(dst);
        dst = outgoing.template DeQue<Elem>();
        DataCopyPad(output[start], dst, DataCopyExtParams{1, uint32_t(length * sizeof(Elem)), 0, 0, 0});
        outgoing.FreeTensor(dst);
    }
}

#define ENTRY(NAME, TYPE, MODE) extern "C" __global__ __aicore__ void NAME(GM_ADDR source, GM_ADDR result, uint64_t total, uint32_t tile, uint32_t width, uint32_t pitch) { transform<TYPE, MODE>(source, result, total, tile, width, pitch); }
ENTRY(silu_bf16, bfloat16_t, 0)
ENTRY(silu_fp32, float, 0)
ENTRY(silu_lanes, bfloat16_t, true)
