#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileSize = 12288;
constexpr uint32_t groupSize = 128;

struct Interval {
    int64_t begin;
    int64_t count;
};

__aicore__ inline Interval partition(int64_t numel) {
    const int64_t groups = (numel - 1) / groupSize + 1;
    const int64_t cores = GetBlockNum();
    const int64_t core = GetBlockIdx();
    const int64_t quotient = groups / cores;
    const int64_t remainder = groups % cores;
    const int64_t begin = (core * quotient + (core < remainder ? core : remainder)) * groupSize;
    const int64_t span = (quotient + (core < remainder)) * groupSize;
    return {begin, span < numel - begin ? span : numel - begin};
}

__aicore__ inline void loadTile(LocalTensor<bfloat16_t> local, GlobalTensor<bfloat16_t> global,
                                uint32_t count, bool aligned) {
    if (aligned && count % 16 == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams transfer{1, count * 2u, 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padding{false, 0, 0, 0};
        DataCopyPad(local, global, transfer, padding);
    }
}

__aicore__ inline void storeTile(GlobalTensor<bfloat16_t> global, LocalTensor<bfloat16_t> local,
                                 uint32_t count, bool aligned) {
    if (aligned && count % 16 == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams transfer{1, count * 2u, 0, 0, 0};
        DataCopyPad(global, local, transfer);
    }
}

__aicore__ inline void squareTile(LocalTensor<bfloat16_t> output, LocalTensor<bfloat16_t> input,
                                  LocalTensor<float> work, uint32_t count) {
    Cast(work, input, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Mul(work, work, work, count);
    PipeBarrier<PIPE_V>();
    Cast(output, work, RoundMode::CAST_RINT, count);
}

__simd_vf__ inline void squareAlignedVF(__ubuf__ bfloat16_t *output, __ubuf__ bfloat16_t *input,
                                      uint16_t groups) {
    static constexpr Reg::CastTrait widen = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    constexpr uint32_t lanes = groupSize / 2;
    uint32_t active = lanes;
    Reg::MaskReg mask = Reg::UpdateMask<float>(active);
    Reg::RegTensor<bfloat16_t> first, second;
    Reg::RegTensor<float> firstWide, secondWide;
    for (uint16_t group = 0; group < groups; ++group) {
        const uint32_t offset = group * groupSize;
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(first, input + offset);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(second, input + offset + lanes);
        Reg::Cast<float, bfloat16_t, widen>(firstWide, first, mask);
        Reg::Cast<float, bfloat16_t, widen>(secondWide, second, mask);
        Reg::Mul(firstWide, firstWide, firstWide, mask);
        Reg::Mul(secondWide, secondWide, secondWide, mask);
        Reg::Cast<bfloat16_t, float, narrow>(first, firstWide, mask);
        Reg::Cast<bfloat16_t, float, narrow>(second, secondWide, mask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(output + offset, first, mask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(output + offset + lanes, second, mask);
    }
}
}

extern "C" __global__ __aicore__ void square_contiguous(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Each DMA segment contains whole BF16 vectors. Any odd vector
    // goes to the second segment. A single vector needs only one slot.
    const uint32_t half=(count/256)*128;
    constexpr uint32_t capacity=16384;
    LocalTensor<bfloat16_t> a(TPosition::VECIN,0,capacity);
    LocalTensor<bfloat16_t> b(TPosition::VECOUT,2*capacity,capacity);
    GlobalTensor<bfloat16_t> x,y;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    x.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    if (half) {
        DataCopy(a,x,half);
        SetFlag<HardEvent::MTE2_V>(0);
    }
    DataCopy(a[half],x[half],count-half);
    SetFlag<HardEvent::MTE2_V>(1);
    if (half) {
        WaitFlag<HardEvent::MTE2_V>(0);
        Mul(b,a,a,half);
        SetFlag<HardEvent::V_MTE3>(0);
    }
    WaitFlag<HardEvent::MTE2_V>(1);
    Mul(b[half],a[half],a[half],count-half);
    SetFlag<HardEvent::V_MTE3>(1);
    if (half) {
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(y,b,half);
    }
    WaitFlag<HardEvent::V_MTE3>(1);
    DataCopy(y[half],b[half],count-half);
}

extern "C" __global__ __aicore__ void square_small_aligned(GM_ADDR input, GM_ADDR output,
                                                          uint32_t quotient, uint32_t remainder) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t core = GetBlockIdx();
    const uint32_t begin = (core * quotient + (core < remainder ? core : remainder)) * groupSize;
    const uint32_t count = (quotient + (core < remainder)) * groupSize;
    GlobalTensor<bfloat16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input) + begin, count);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output) + begin, count);
    constexpr uint32_t outputOffset = tileSize * sizeof(bfloat16_t);
    LocalTensor<bfloat16_t> localInput(TPosition::VECIN, 0, tileSize);
    LocalTensor<bfloat16_t> localOutput(TPosition::VECOUT, outputOffset, tileSize);
    DataCopy(localInput, source, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    squareAlignedVF(reinterpret_cast<__ubuf__ bfloat16_t *>(localOutput.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ bfloat16_t *>(localInput.GetPhyAddr()),
                    static_cast<uint16_t>(count / groupSize));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(destination, localOutput, count);
}

extern "C" __global__ __aicore__ void square_small(GM_ADDR input, GM_ADDR output, int64_t numel) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const Interval range = partition(numel);
    const uint32_t count = static_cast<uint32_t>(range.count);
    GlobalTensor<bfloat16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input) + range.begin, count);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output) + range.begin, count);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> inputBuffer, workBuffer, outputBuffer;
    pipe.InitBuffer(inputBuffer, tileSize * sizeof(bfloat16_t));
    pipe.InitBuffer(workBuffer, tileSize * sizeof(float));
    pipe.InitBuffer(outputBuffer, tileSize * sizeof(bfloat16_t));
    auto localInput = inputBuffer.Get<bfloat16_t>();
    auto work = workBuffer.Get<float>();
    auto localOutput = outputBuffer.Get<bfloat16_t>();
    loadTile(localInput, source, count, (reinterpret_cast<uint64_t>(input) & 31u) == 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    squareTile(localOutput, localInput, work, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    storeTile(destination, localOutput, count, (reinterpret_cast<uint64_t>(output) & 31u) == 0);
}

extern "C" __global__ __aicore__ void square_stream(GM_ADDR input, GM_ADDR output, int64_t numel) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const Interval range = partition(numel);
    GlobalTensor<bfloat16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input) + range.begin, range.count);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output) + range.begin, range.count);
    const bool inputAligned = (reinterpret_cast<uint64_t>(input) & 31u) == 0;
    const bool outputAligned = (reinterpret_cast<uint64_t>(output) & 31u) == 0;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<QuePosition::VECCALC> workBuffer;
    pipe.InitBuffer(inputQueue, 2, tileSize * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 2, tileSize * sizeof(bfloat16_t));
    pipe.InitBuffer(workBuffer, tileSize * sizeof(float));
    auto work = workBuffer.Get<float>();
    for (int64_t offset = 0; offset < range.count; offset += tileSize) {
        const int64_t remaining = range.count - offset;
        const uint32_t count = remaining < tileSize ? static_cast<uint32_t>(remaining) : tileSize;
        auto loading = inputQueue.AllocTensor<bfloat16_t>();
        loadTile(loading, source[offset], count, inputAligned);
        inputQueue.EnQue(loading);
        auto localInput = inputQueue.DeQue<bfloat16_t>();
        auto localOutput = outputQueue.AllocTensor<bfloat16_t>();
        squareTile(localOutput, localInput, work, count);
        outputQueue.EnQue(localOutput);
        inputQueue.FreeTensor(localInput);
        auto storing = outputQueue.DeQue<bfloat16_t>();
        storeTile(destination[offset], storing, count, outputAligned);
        outputQueue.FreeTensor(storing);
    }
}
