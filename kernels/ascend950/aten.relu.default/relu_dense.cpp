#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kVector = 128;
constexpr uint32_t kSmallTile = 2048;
constexpr uint32_t kAlignedSmallTile = 16384;
constexpr uint32_t kStreamTile = 8192;

struct BlockRange {
    uint64_t start;
    uint64_t count;
};

__aicore__ inline BlockRange Partition(uint64_t total)
{
    const uint64_t groups = (total + kVector - 1) / kVector;
    const uint64_t blocks = GetBlockNum();
    const uint64_t block = GetBlockIdx();
    const uint64_t base = groups / blocks;
    const uint64_t extra = groups % blocks;
    const uint64_t start = (block * base + (block < extra ? block : extra)) * kVector;
    const uint64_t span = (base + (block < extra)) * kVector;
    return {start, span < total - start ? span : total - start};
}

__aicore__ inline void LoadTile(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                                uint32_t count, bool aligned)
{
    if (aligned && count % 16 == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, count * 2, 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padding{};
        DataCopyPad(dst, src, params, padding);
    }
}

__aicore__ inline void StoreTile(GlobalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src,
                                 uint32_t count, bool aligned)
{
    if (aligned && count % 16 == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, count * 2, 0, 0, 0};
        DataCopyPad(dst, src, params);
    }
}

template <uint32_t Capacity>
class ReluMath {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(values, Capacity * sizeof(float));
        pipe.InitBuffer(zeros, Capacity * sizeof(float));
        pipe.InitBuffer(negative, Capacity / 8);
    }

    __aicore__ inline void Compute(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src,
                                   uint32_t count)
    {
        auto wide = values.Get<float>();
        auto zero = zeros.Get<float>();
        auto mask = negative.Get<uint8_t>();
        Cast(wide, src, RoundMode::CAST_NONE, count);
        Duplicate(zero, 0.0f, count);
        Compare(mask, wide, zero, CMPMODE::LT, count);
        Select(wide, mask, zero, wide, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        Cast(dst, wide, RoundMode::CAST_RINT, count);
    }

private:
    TBuf<TPosition::VECCALC> values;
    TBuf<TPosition::VECCALC> zeros;
    TBuf<TPosition::VECCALC> negative;
};

template <HardEvent Event>
__aicore__ inline void Synchronize(TPipe& pipe)
{
    const auto eventId = pipe.FetchEventID(Event);
    SetFlag<Event>(eventId);
    WaitFlag<Event>(eventId);
}

__aicore__ inline void SmallRelu(GM_ADDR input, GM_ADDR output, uint64_t total)
{
    const auto range = Partition(total);
    const uint32_t count = static_cast<uint32_t>(range.count);
    GlobalTensor<bfloat16_t> src;
    GlobalTensor<bfloat16_t> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input) + range.start, count);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + range.start, count);
    TPipe pipe;
    TBuf<TPosition::VECIN> inputBuffer;
    TBuf<TPosition::VECOUT> outputBuffer;
    ReluMath<kSmallTile> math;
    pipe.InitBuffer(inputBuffer, kSmallTile * sizeof(bfloat16_t));
    pipe.InitBuffer(outputBuffer, kSmallTile * sizeof(bfloat16_t));
    math.Init(pipe);
    auto localInput = inputBuffer.Get<bfloat16_t>();
    auto localOutput = outputBuffer.Get<bfloat16_t>();
    LoadTile(localInput, src, count, reinterpret_cast<uint64_t>(input) % 32 == 0);
    Synchronize<HardEvent::MTE2_V>(pipe);
    math.Compute(localOutput, localInput, count);
    Synchronize<HardEvent::V_MTE3>(pipe);
    StoreTile(dst, localOutput, count, reinterpret_cast<uint64_t>(output) % 32 == 0);
}

class StreamingRelu {
public:
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR output, uint64_t total)
    {
        const auto range = Partition(total);
        src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input) + range.start, range.count);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + range.start, range.count);
        if (total > (128ULL << 20) / sizeof(bfloat16_t))
            src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        inputAligned = reinterpret_cast<uint64_t>(input) % 32 == 0;
        outputAligned = reinterpret_cast<uint64_t>(output) % 32 == 0;
        pipe.InitBuffer(inputs, 2, kStreamTile * sizeof(bfloat16_t));
        pipe.InitBuffer(outputs, 2, kStreamTile * sizeof(bfloat16_t));
        math.Init(pipe);
        for (uint64_t offset = 0; offset < range.count; offset += kStreamTile) {
            const uint64_t remaining = range.count - offset;
            const uint32_t count = remaining < kStreamTile ? remaining : kStreamTile;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(uint64_t offset, uint32_t count)
    {
        auto tile = inputs.AllocTensor<bfloat16_t>();
        LoadTile(tile, src[offset], count, inputAligned);
        inputs.EnQue(tile);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto localInput = inputs.DeQue<bfloat16_t>();
        auto localOutput = outputs.AllocTensor<bfloat16_t>();
        math.Compute(localOutput, localInput, count);
        outputs.EnQue(localOutput);
        inputs.FreeTensor(localInput);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t count)
    {
        auto tile = outputs.DeQue<bfloat16_t>();
        StoreTile(dst[offset], tile, count, outputAligned);
        outputs.FreeTensor(tile);
    }

    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputs;
    TQue<TPosition::VECOUT, 2> outputs;
    ReluMath<kStreamTile> math;
    GlobalTensor<bfloat16_t> src;
    GlobalTensor<bfloat16_t> dst;
    bool inputAligned;
    bool outputAligned;
};
}

template <bool MayHaveSingle>
__aicore__ inline void reluTile(LocalTensor<bfloat16_t> localOutput,
                                  LocalTensor<bfloat16_t> localInput, uint32_t count) {
    const uint16_t pairs = count / (2 * kVector);
    const uint16_t tail = MayHaveSingle ? ((count / kVector) & 1U) : 0U;
    auto src = reinterpret_cast<__ubuf__ bfloat16_t*>(localInput.GetPhyAddr());
    auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(localOutput.GetPhyAddr());
    __VEC_SCOPE__ {
        Reg::RegTensor<bfloat16_t> even, odd, zero, evenOut, oddOut;
        Reg::MaskReg lowEven, lowOdd;
        auto full = Reg::CreateMask<bfloat16_t>();
        Reg::Duplicate<bfloat16_t>(zero, static_cast<bfloat16_t>(0.0f));
        // Each double-register transfer is unmasked and covers 512 bytes.
        for (uint16_t i = 0; i < pairs; ++i) {
            const uint32_t offset = i * (2 * kVector);
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_DINTLV_B16>(even, odd, src + offset);
            Reg::Compare<bfloat16_t, CMPMODE::LT>(lowEven, even, zero, full);
            Reg::Compare<bfloat16_t, CMPMODE::LT>(lowOdd, odd, zero, full);
            Reg::Select(evenOut, zero, even, lowEven);
            Reg::Select(oddOut, zero, odd, lowOdd);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_INTLV_B16>(
                dst + offset, evenOut, oddOut, full);
        }
        for (uint16_t i = 0; i < tail; ++i) {
            const uint32_t offset = pairs * (2 * kVector);
            Reg::LoadAlign(even, src + offset);
            Reg::Compare<bfloat16_t, CMPMODE::LT>(lowEven, even, zero, full);
            Reg::Select(evenOut, zero, even, lowEven);
            Reg::StoreAlign(dst + offset, evenOut, full);
        }
    }
}

__aicore__ inline void RunAlignedTile(GM_ADDR input, GM_ADDR output, uint32_t count) {
    // Two disjoint half-tiles. Launch the second input before consuming
    // the first. Each store can drain independently from its own region.
    constexpr uint32_t capacity = 32768 / sizeof(bfloat16_t);
    constexpr uint32_t lanes = 256 / sizeof(bfloat16_t);
    constexpr uint32_t slot = capacity / 2;
    GlobalTensor<bfloat16_t> x, y;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    x.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    LocalTensor<bfloat16_t> a(TPosition::VECIN, 0, capacity);
    LocalTensor<bfloat16_t> b(TPosition::VECOUT, 32768 + 256, capacity);
    // Split at the nearest pair boundary, resolving ties toward the
    // suffix. Only the second bank can contain an unpaired register.
    const uint32_t p = ((count / lanes + 1) / 4) * (2 * lanes);
    if (p) {
        DataCopy(a, x, p);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    DataCopy(a[slot], x[p], count - p);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if (p) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        reluTile<false>(b, a, p);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    reluTile<true>(b[slot], a[slot], count - p);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    if (p) {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(y, b, p);
    }
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(y[p], b[slot], count - p);
}

extern "C" __global__ __aicore__ void relu_small_aligned(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunAlignedTile(input, output, count);
}

extern "C" __global__ __aicore__ void relu_small(GM_ADDR input, GM_ADDR output, uint64_t total)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SmallRelu(input, output, total);
}

extern "C" __global__ __aicore__ void relu_stream(GM_ADDR input, GM_ADDR output, uint64_t total)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t blocks = GetBlockNum();
    if (total <= static_cast<uint64_t>(blocks) * kAlignedSmallTile &&
        total % kVector == 0 &&
        ((reinterpret_cast<uint64_t>(input) | reinterpret_cast<uint64_t>(output)) & 31U) == 0) {
        const uint32_t groups = static_cast<uint32_t>(total / kVector);
        const uint32_t block = GetBlockIdx();
        const uint32_t base = groups / blocks;
        const uint32_t extra = groups - base * blocks;
        const uint32_t first = block * base + (block < extra ? block : extra);
        const uint32_t count = (base + (block < extra)) * kVector;
        const uint32_t offset = first * kVector * sizeof(bfloat16_t);
        RunAlignedTile(input + offset, output + offset, count);
        return;
    }
    StreamingRelu kernel;
    kernel.Run(input, output, total);
}
