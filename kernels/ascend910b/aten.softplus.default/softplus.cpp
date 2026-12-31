#include "kernel_operator.h"
using namespace AscendC;

template<class Storage>
__aicore__ inline void load_tile(LocalTensor<Storage> local, GlobalTensor<Storage> global, uint32_t count) {
    if (count % (32 / sizeof(Storage)) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(Storage)), 0, 0, 0};
        DataCopyPadExtParams<Storage> pad{};
        DataCopyPad(local, global, params, pad);
    }
}

template<class Storage>
__aicore__ inline void store_tile(GlobalTensor<Storage> global, LocalTensor<Storage> local, uint32_t count) {
    if (count % (32 / sizeof(Storage)) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(Storage)), 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

template<class Storage, int capacity, bool Compensate>
__aicore__ inline void compute_default(GM_ADDR input, GM_ADDR output, uint32_t total) {
    GlobalTensor<Storage> src, dst;
    src.SetGlobalBuffer((__gm__ Storage*)input);
    dst.SetGlobalBuffer((__gm__ Storage*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, capacity * 16);
    auto base = arena.Get<float>();
    auto raw = base.template ReinterpretCast<Storage>();
    auto values = base[capacity];
    auto correction = base[2 * capacity];
    auto positive = base[3 * capacity];
    const uint64_t step = static_cast<uint64_t>(GetBlockNum()) * capacity;
    for (uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * capacity; offset < total; offset += step) {
        const uint32_t remain = total - offset;
        const uint32_t count = remain < capacity ? remain : capacity;
        load_tile(raw, src[offset], count);
        if constexpr (!Compensate) {
            Duplicate(correction.template ReinterpretCast<uint32_t>(), 0x80000000u, count);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(Storage) == 2) Cast(values, raw, RoundMode::CAST_NONE, count);
        else values = base;
        if constexpr (Compensate) {
            Abs(correction, values, count);
            Maxs(positive, values, 0.0f, count);
            Muls(correction, correction, -1.0f, count);
            Exp(correction, correction, count);
        } else {
            auto bits = correction.template ReinterpretCast<uint16_t>();
            Or(bits, bits, values.template ReinterpretCast<uint16_t>(), count * 2u);
            Exp(correction, correction, count);
            Maxs(positive, values, 0.0f, count);
        }
        if constexpr (Compensate) {
            auto sum = base[capacity];
            Adds(sum, correction, 1.0f, count);
            Adds(base, sum, -1.0f, count);
            Sub(base, correction, base, count);
            Div(base, base, sum, count);
            Ln(correction, sum, count);
            Add(correction, correction, base, count);
        } else {
            Adds(correction, correction, 1.0f, count);
            Ln(correction, correction, count);
        }
        Add(values, positive, correction, count);
        if constexpr (sizeof(Storage) == 2) Cast(raw, values, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        store_tile(dst[offset], raw, count);
        if (offset + step < total) PipeBarrier<PIPE_ALL>();
    }
}

template<bool BlockAligned>
__aicore__ inline void compute_vector_default(GM_ADDR input, GM_ADDR output, uint32_t total) {
    constexpr uint32_t lanes = 256u / sizeof(float);
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer((__gm__ float*)input);
    dst.SetGlobalBuffer((__gm__ float*)output);
    LocalTensor<float> x(TPosition::VECCALC, 0u, lanes);
    LocalTensor<float> correction(TPosition::VECCALC, lanes * sizeof(float), lanes);
    DataCopyParams blocks{1, static_cast<uint16_t>(total / (32u / sizeof(float))), 0, 0};
    DataCopyExtParams transfer{1, static_cast<uint32_t>(total * sizeof(float)), 0, 0, 0};
    if constexpr (BlockAligned) {
        DataCopy(x, src, blocks);
    } else {
        DataCopyPadExtParams<float> pad{};
        DataCopyPad(x, src, transfer, pad);
    }
    Duplicate(correction.ReinterpretCast<uint32_t>(), 0x80000000u, lanes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto bits = correction.ReinterpretCast<uint16_t>();
    Or(bits, bits, x.ReinterpretCast<uint16_t>(), total * 2u);
    Exp(correction, correction, lanes);
    Maxs(x, x, 0.0f, total);
    Adds(correction, correction, 1.0f, lanes);
    Ln(correction, correction, lanes);
    Add(x, x, correction, total);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (BlockAligned) DataCopy(dst, x, blocks);
    else DataCopyPad(dst, x, transfer);
}
extern "C" __global__ __aicore__ void sp_vector_default(GM_ADDR input, GM_ADDR output, uint32_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    compute_vector_default<false>(input, output, total);
}
extern "C" __global__ __aicore__ void sp_vector_aligned(GM_ADDR input, GM_ADDR output, uint32_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    compute_vector_default<true>(input, output, total);
}
extern "C" __global__ __aicore__ void sp_tiled_default(GM_ADDR input, GM_ADDR output, uint32_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    compute_default<float, 4096, true>(input, output, total);
}
extern "C" __global__ __aicore__ void sp_bf_single_wave(GM_ADDR input, GM_ADDR output, uint32_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 512u;
    constexpr uint32_t lanes = 256u / sizeof(float);
    const uint32_t offset = GetBlockIdx() * capacity;
    const uint32_t remain = total - offset;
    const uint32_t count = remain < capacity ? remain : capacity;
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer((__gm__ bfloat16_t*)input + offset);
    dst.SetGlobalBuffer((__gm__ bfloat16_t*)output + offset);
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0u, capacity);
    LocalTensor<float> x(TPosition::VECCALC, 1024u, capacity);
    LocalTensor<float> correction(TPosition::VECCALC, 3072u, capacity);
    LocalTensor<uint32_t> sign(TPosition::VECCALC, 5120u, lanes);
    DataCopyParams blocks{1, static_cast<uint16_t>(count / 16u), 0, 0};
    DataCopy(raw, src, blocks);
    Duplicate(sign, 0x80000000u, lanes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(x, raw, RoundMode::CAST_NONE, count);
    BinaryRepeatParams broadcast{1, 1, 1, 8, 8, 0};
    Or(correction.ReinterpretCast<uint16_t>(), x.ReinterpretCast<uint16_t>(),
       sign.ReinterpretCast<uint16_t>(), static_cast<uint64_t>(lanes * 2u),
       static_cast<uint8_t>(count / lanes), broadcast);
    Exp(correction, correction, count);
    Maxs(x, x, 0.0f, count);
    Adds(correction, correction, 1.0f, count);
    Ln(correction, correction, count);
    Add(x, x, correction, count);
    Cast(raw, x, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, raw, blocks);
}
extern "C" __global__ __aicore__ void sp_bf_default(GM_ADDR input, GM_ADDR output, uint32_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    compute_default<bfloat16_t, 512, false>(input, output, total);
}

template<class Storage, int Capacity, bool UnitBeta = false>
__aicore__ inline void compute(GM_ADDR input, GM_ADDR output, uint32_t total, float beta, float threshold) {
    GlobalTensor<Storage> src, dst;
    src.SetGlobalBuffer((__gm__ Storage*)input);
    dst.SetGlobalBuffer((__gm__ Storage*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, Capacity * 32);
    auto base = arena.Get<float>();
    for (uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * Capacity; offset < total; offset += static_cast<uint64_t>(GetBlockNum()) * Capacity) {
        auto raw = base.template ReinterpretCast<Storage>();
        auto x = base[Capacity];
        auto z = base[2 * Capacity];
        auto u = base[3 * Capacity];
        auto sum = base[4 * Capacity];
        auto residual = base[5 * Capacity];
        auto value = base[6 * Capacity];
        auto mask = base[7 * Capacity].template ReinterpretCast<uint8_t>();
        uint32_t count = total-offset < Capacity ? total-offset : Capacity;
        uint32_t lanes = (count+63)/64*64;
        load_tile(raw, src[offset], count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(Storage)==2) Cast(x, raw, RoundMode::CAST_NONE, count);
        else x = raw.template ReinterpretCast<float>();
        auto scaled = z;
        if constexpr (UnitBeta) scaled = x;
        else Muls(z, x, beta, count);
        CompareScalar(mask, scaled, threshold, CMPMODE::GT, lanes);
        Abs(u, scaled, count);
        Muls(u, u, -1.0f, count);
        Exp(u, u, count);
        Adds(sum, u, 1.0f, count);
        Adds(residual, sum, -1.0f, count);
        Sub(residual, u, residual, count);
        Div(residual, residual, sum, count);
        Ln(value, sum, count);
        Add(value, value, residual, count);
        Maxs(z, scaled, 0.0f, count);
        Add(value, value, z, count);
        if constexpr (!UnitBeta) Muls(value, value, 1.0f/beta, count);
        Select(value, mask, x, value, SELMODE::VSEL_TENSOR_TENSOR_MODE, lanes);
        if constexpr (sizeof(Storage)==2) Cast(raw, value, RoundMode::CAST_RINT, count);
        else raw = value.template ReinterpretCast<Storage>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        store_tile(dst[offset], raw, count);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void sp_large(GM_ADDR input, GM_ADDR output, uint32_t total, float beta, float threshold) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); compute<float,1024>(input,output,total,beta,threshold);
}
extern "C" __global__ __aicore__ void sp_bf(GM_ADDR input, GM_ADDR output, uint32_t total, float beta, float threshold) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); compute<bfloat16_t,256>(input,output,total,beta,threshold);
}
extern "C" __global__ __aicore__ void sp_unit(GM_ADDR input, GM_ADDR output, uint32_t total, float threshold) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); compute<float,1024,true>(input,output,total,1.0f,threshold);
}
extern "C" __global__ __aicore__ void sp_bf_unit(GM_ADDR input, GM_ADDR output, uint32_t total, float threshold) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); compute<bfloat16_t,256,true>(input,output,total,1.0f,threshold);
}

extern "C" void softplus_launch(void* stream, uint8_t* input, uint8_t* output, uint32_t total, uint32_t bf, float beta, float threshold) {
    if (total == 0) return;
    const bool defaults = beta == 1.0f && threshold == 20.0f;
    const uint32_t tile = defaults ? (bf ? 512u : 4096u) : (bf ? 256u : 1024u);
    const uint32_t tiles = 1u + (total - 1u) / tile;
    const uint32_t blocks = tiles < 32u ? tiles : 32u;
    if (defaults) {
        if (bf) {
            const uintptr_t alignment = reinterpret_cast<uintptr_t>(input) |
                reinterpret_cast<uintptr_t>(output);
            if (tiles <= 32u && total % (256u / sizeof(float)) == 0u &&
                (alignment & 31u) == 0u)
                sp_bf_single_wave<<<blocks,nullptr,stream>>>(input,output,total);
            else
                sp_bf_default<<<blocks,nullptr,stream>>>(input,output,total);
        }
        else if (total <= 64u) {
            const uintptr_t alignment = reinterpret_cast<uintptr_t>(input) |
                reinterpret_cast<uintptr_t>(output) | static_cast<uintptr_t>(total * sizeof(float));
            if ((alignment & 31u) == 0u)
                sp_vector_aligned<<<1,nullptr,stream>>>(input,output,total);
            else
                sp_vector_default<<<1,nullptr,stream>>>(input,output,total);
        }
        else sp_tiled_default<<<blocks,nullptr,stream>>>(input,output,total);
    } else if (beta == 1.0f) {
        if (bf) sp_bf_unit<<<blocks,nullptr,stream>>>(input,output,total,threshold);
        else sp_unit<<<blocks,nullptr,stream>>>(input,output,total,threshold);
    } else if (bf) sp_bf<<<blocks,nullptr,stream>>>(input,output,total,beta,threshold);
    else sp_large<<<blocks,nullptr,stream>>>(input,output,total,beta,threshold);
}
