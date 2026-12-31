#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void loadTile(LocalTensor<float> local, GM_ADDR src, uint32_t count) {
    GlobalTensor<float> input;
    input.SetGlobalBuffer((__gm__ float*)src, count);
    if (!(count & 7) && !(reinterpret_cast<uint64_t>(src) & 31)) {
        DataCopy(local, input, count);
    } else {
        DataCopyPad(local, input, DataCopyExtParams{1, count * 4, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
    }
}

__aicore__ inline void storeTile(GM_ADDR dst, LocalTensor<float> local, uint32_t count) {
    GlobalTensor<float> output;
    output.SetGlobalBuffer((__gm__ float*)dst, count);
    if (!(count & 7) && !(reinterpret_cast<uint64_t>(dst) & 31)) {
        DataCopy(output, local, count);
    } else {
        DataCopyPad(output, local, DataCopyExtParams{1, count * 4, 0, 0, 0});
    }
}

// The host explicitly owns a complete 32-byte allocation for this
// scalar. Materialize every byte before issuing the aligned block write.
extern "C" __global__ __aicore__ void owned_block_vec(GM_ADDR src, GM_ADDR dst) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t lanes = 32 / sizeof(float);
    LocalTensor<float> result(TPosition::VECOUT, 0, lanes);
    union FloatBits { uint32_t bits; float value; };
    FloatBits x;
    x.bits = AscendC::ReadGmBypassDCache<uint32_t>(reinterpret_cast<__gm__ uint32_t*>(src));
    auto tail = result.ReinterpretCast<uint64_t>();
    tail.SetValue(1, uint64_t{0});
    tail.SetValue(2, uint64_t{0});
    tail.SetValue(3, uint64_t{0});
    result.SetValue(1, 0.0f);
    const float root = sqrt(x.value);
    result.SetValue(0, 1.0f / root);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    GlobalTensor<float> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst), lanes);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(target, result, lanes);
}

extern "C" __global__ __aicore__ void single_block_vec(GM_ADDR src, GM_ADDR dst) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // One FP32 word. The scalar load does not allocate a DCache line.
    union FloatBits { uint32_t bits; float value; };
    FloatBits input;
    input.bits = AscendC::ReadGmBypassDCache<uint32_t>(reinterpret_cast<__gm__ uint32_t*>(src));
    const float root = sqrt(input.value);
    LocalTensor<float> result(TPosition::VECOUT, 0, 32 / sizeof(float));
    result.SetValue(0, 1.0f / root);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    GlobalTensor<float> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst), 1);
    const DataCopyExtParams word{1, sizeof(float), 0, 0, 0};
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(target, result, word);
}

__aicore__ inline void computeOneVector(GM_ADDR src, GM_ADDR dst, uint32_t count) {
    LocalTensor<float> input(TPosition::VECIN, 0, 64);
    LocalTensor<float> root(TPosition::VECCALC, 256, 64);
    LocalTensor<float> ones(TPosition::VECCALC, 512, 64);
    LocalTensor<float> result(TPosition::VECOUT, 768, 64);
    GlobalTensor<float> srcGm, dstGm;
    srcGm.SetGlobalBuffer((__gm__ float*)src, count);
    dstGm.SetGlobalBuffer((__gm__ float*)dst, count);
    const DataCopyExtParams transfer{1, count * 4, 0, 0, 0};
    DataCopyPad(input, srcGm, transfer, DataCopyPadExtParams<float>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Duplicate(ones, 1.0f, 64);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Sqrt(root, input, count, 1, UnaryRepeatParams{1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    Div(result, ones, root, count, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(dstGm, result, transfer);
}

extern "C" __global__ __aicore__ void single_vec(GM_ADDR src, GM_ADDR dst, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    computeOneVector(src, dst, count);
}

extern "C" __global__ __aicore__ void aligned_vec(GM_ADDR src, GM_ADDR dst, uint64_t descriptor) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<float> input(TPosition::VECIN, 0, 64);
    LocalTensor<float> output(TPosition::VECOUT, 256, 64);
    GlobalTensor<float> srcGm, dstGm;
    srcGm.SetGlobalBuffer((__gm__ float*)src);
    dstGm.SetGlobalBuffer((__gm__ float*)dst);
    const DataCopyParams blocks{1, static_cast<uint8_t>(descriptor), 0, 0};
    DataCopy(input, srcGm, blocks);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetMaskNorm();
    SetVectorMask<float>(0, descriptor | uint64_t{0xff});
    Duplicate<float, false>(output, 1.0f, MASK_PLACEHOLDER, 1, 1, 8);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Sqrt<float, false>(input, input, MASK_PLACEHOLDER, 1, UnaryRepeatParams{1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    Div<float, false>(output, output, input, MASK_PLACEHOLDER, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dstGm, output, blocks);
}

extern "C" __global__ __aicore__ void stream_vec(GM_ADDR src, GM_ADDR dst, uint64_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (total <= 48ULL * 64) {
        const uint32_t base = uint32_t(GetBlockIdx()) * 64;
        if (base >= total) return;
        const uint32_t remaining = uint32_t(total) - base;
        computeOneVector(src + base * 4, dst + base * 4, remaining < 64 ? remaining : 64);
        return;
    }
    if (total <= 48ULL * 8192) {
        constexpr uint32_t capacity = 8192;
        const uint32_t blocks = GetBlockNum();
        const uint32_t id = GetBlockIdx();
        const uint32_t groups = (uint32_t(total) + 63) / 64;
        const uint32_t each = groups / blocks;
        const uint32_t extra = groups % blocks;
        const uint32_t base = (id * each + (id < extra ? id : extra)) * 64;
        const uint32_t span = (each + (id < extra ? 1 : 0)) * 64;
        if (base >= total) return;
        const uint32_t count = uint32_t(total) - base < span ? uint32_t(total) - base : span;
        LocalTensor<float> input(TPosition::VECIN, 0, capacity);
        LocalTensor<float> root(TPosition::VECCALC, capacity * 4, capacity);
        LocalTensor<float> result(TPosition::VECOUT, capacity * 8, capacity);
        LocalTensor<float> ones(TPosition::VECCALC, capacity * 12, 64);
        loadTile(input, src + base * 4, count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate(ones, 1.0f, 64);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Sqrt(root, input, count);
        PipeBarrier<PIPE_V>();
        const uint32_t full = count / 64;
        const uint32_t tail = count % 64;
        if (full) {
            Div(result, ones, root, 64, uint8_t(full), BinaryRepeatParams{1, 1, 1, 8, 0, 8});
        }
        if (tail) {
            Div(result[full * 64], ones, root[full * 64], tail, 1, BinaryRepeatParams{1, 1, 1, 8, 0, 8});
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        storeTile(dst + base * 4, result, count);
        return;
    }
    constexpr uint32_t tile = 4096;
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputs;
    TQue<TPosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> roots, numerators;
    pipe.InitBuffer(inputs, 2, tile * 4);
    pipe.InitBuffer(outputs, 2, tile * 4);
    pipe.InitBuffer(roots, tile * 4);
    pipe.InitBuffer(numerators, tile * 4);
    auto root = roots.Get<float>();
    auto ones = numerators.Get<float>();
    Duplicate(ones, 1.0f, tile);
    for (uint64_t base = GetBlockIdx() * tile; base < total; base += GetBlockNum() * tile) {
        uint32_t count = total - base < tile ? total - base : tile;
        auto slot = inputs.AllocTensor<float>();
        loadTile(slot, src + base * 4, count);
        inputs.EnQue(slot);
        auto input = inputs.DeQue<float>();
        auto result = outputs.AllocTensor<float>();
        PipeBarrier<PIPE_V>();
        Sqrt(root, input, count);
        inputs.FreeTensor(input);
        PipeBarrier<PIPE_V>();
        Div(result, ones, root, count);
        outputs.EnQue(result);
        auto output = outputs.DeQue<float>();
        storeTile(dst + base * 4, output, count);
        outputs.FreeTensor(output);
    }
}
