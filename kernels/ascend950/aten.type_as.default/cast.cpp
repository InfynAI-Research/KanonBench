#include "kernel_operator.h"
using namespace AscendC;
    constexpr Reg::CastTrait ScaleWiden = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                      Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    constexpr Reg::CastTrait ScaleNarrow = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    constexpr Reg::CastTrait WriteNarrowOdd = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT,
                                             Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    constexpr Reg::CastTrait MergeNarrowEven = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                              Reg::MaskMergeMode::MERGING, RoundMode::CAST_RINT};



template<class Src, class Dst, RoundMode rounding>
__aicore__ inline void convert(GM_ADDR input, GM_ADDR output, uint32_t count) {
    constexpr uint32_t maxTile = 16384;
    uint32_t blocks = GetBlockNum();
    uint32_t index = GetBlockIdx();
    uint32_t units = (count + 15) / 16;
    uint32_t begin = 16 * (uint32_t)(((uint64_t)units * index) / blocks);
    uint32_t end = 16 * (uint32_t)(((uint64_t)units * (index + 1)) / blocks);
    GlobalTensor<Src> source;
    GlobalTensor<Dst> destination;
    source.SetGlobalBuffer((__gm__ Src*)input);
    destination.SetGlobalBuffer((__gm__ Dst*)output);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    uint32_t size = end - begin < maxTile ? end - begin : maxTile;
    if (!size) return;
    if (end > count) end = count;
    pipe.InitBuffer(inQueue, 2, size * sizeof(Src));
    pipe.InitBuffer(outQueue, 2, size * sizeof(Dst));
    for (uint32_t offset = begin; offset < end; offset += size) {
        uint32_t length = end - offset < size ? end - offset : size;
        auto localIn = inQueue.AllocTensor<Src>();
        if (length % 16 == 0 && (reinterpret_cast<uint64_t>(input) & 31U) == 0) DataCopy(localIn, source[offset], length);
        else DataCopyPad(localIn, source[offset], DataCopyExtParams{1, uint32_t(length * sizeof(Src)), 0, 0, 0},
                         DataCopyPadExtParams<Src>{});
        inQueue.EnQue(localIn);
        localIn = inQueue.DeQue<Src>();
        auto localOut = outQueue.AllocTensor<Dst>();
        Cast(localOut, localIn, rounding, length);
        inQueue.FreeTensor(localIn);
        outQueue.EnQue(localOut);
        localOut = outQueue.DeQue<Dst>();
        if (length % 16 == 0) DataCopy(destination[offset], localOut, length);
        else DataCopyPad(destination[offset], localOut, DataCopyExtParams{1, uint32_t(length * sizeof(Dst)), 0, 0, 0});
        outQueue.FreeTensor(localOut);
    }
}


// Whole aligned groups fit into one private UB. Transfer lengths are bytes.
// Input and output own disjoint regions for the entire invocation.
template <bool Widen>
__aicore__ inline void CastBytes(GM_ADDR input, GM_ADDR output, uint32_t count) {
    constexpr uint32_t capacity = 203136 / (6 * 128) * 128;
    constexpr uint32_t srcBytes = Widen ? 2 : 4;
    constexpr uint32_t dstBytes = Widen ? 4 : 2;
    static_assert(capacity * (srcBytes + dstBytes) <= 203136);
    LocalTensor<uint16_t> a(TPosition::VECIN, 0, capacity * srcBytes / 2);
    LocalTensor<uint16_t> b(TPosition::VECOUT, capacity * srcBytes, capacity * dstBytes / 2);
    auto src = (__ubuf__ uint16_t*)a.GetPhyAddr();
    auto dst = (__ubuf__ uint16_t*)b.GetPhyAddr();
    const uint32_t inBytes = count * srcBytes;
    const uint32_t outBytes = count * dstBytes;
    // The input is consumed once. Use the GlobalTensor read API so
    // the cache hint is attached to the actual transfer.
    GlobalTensor<uint16_t> x;
    x.SetGlobalBuffer((__gm__ uint16_t*)input);
    x.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(a, x, inBytes / 2);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint16_t loops = count / 128;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (Widen) {
        // BF16 is the most significant half of the corresponding float.
        __VEC_SCOPE__ {
            Reg::RegTensor<uint16_t> bits, low;
            auto mask = Reg::CreateMask<uint16_t>();
            Reg::Duplicate(low, static_cast<uint16_t>(0), mask);
            for (uint16_t i = 0; i < loops; ++i) {
                Reg::LoadAlign(bits, src + i * 128);
                Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_INTLV_B16>(
                    dst + i * 256, low, bits, mask);
            }
        }
    } else {
        auto floats = (__ubuf__ float*)src;
        auto halves = (__ubuf__ bfloat16_t*)dst;
        __VEC_SCOPE__ {
            // Write the odd halfwords first. This device allows a
            // merging FP32-to-BF16 cast only into the low halfwords.
            Reg::RegTensor<float> even, odd;
            Reg::RegTensor<bfloat16_t> packed;
            auto valid = Reg::CreateMask<float>();
            auto all = Reg::CreateMask<uint16_t>();
            for (uint16_t i = 0; i < loops; ++i) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(
                    even, odd, floats + i * 128);
                Reg::Cast<bfloat16_t, float, WriteNarrowOdd>(packed, odd, valid);
                Reg::Cast<bfloat16_t, float, MergeNarrowEven>(packed, even, valid);
                Reg::StoreAlign(halves + i * 128, packed, all);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<uint16_t> y;
    y.SetGlobalBuffer((__gm__ uint16_t*)output);
    y.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(y, b, outBytes / 2);
}

extern "C" __global__ __aicore__ void widen_vf(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CastBytes<true>(input, output, count);
}

extern "C" __global__ __aicore__ void narrow_vf(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CastBytes<false>(input, output, count);
}

extern "C" __global__ __aicore__ void widen_bf(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    convert<bfloat16_t, float, RoundMode::CAST_NONE>(input, output, count);
}

extern "C" __global__ __aicore__ void narrow_bf(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    convert<float, bfloat16_t, RoundMode::CAST_RINT>(input, output, count);
}

extern "C" __global__ __aicore__ void expand_bool(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint32_t> source;
    GlobalTensor<int32_t> destination;
    source.SetGlobalBuffer((__gm__ uint32_t*)input);
    destination.SetGlobalBuffer((__gm__ int32_t*)output);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> staging;
    TQue<QuePosition::VECOUT, 1> outQueue;
    pipe.InitBuffer(staging, 32);
    pipe.InitBuffer(outQueue, 1, (count + 31) & ~31U);
    auto scalar = staging.Get<uint32_t>();
    DataCopyExtParams transfer{1, 4, 0, 0, 0};
    DataCopyPadExtParams<uint32_t> padding{false, 0, 0, 0};
    DataCopyPad(scalar, source, transfer, padding);
    auto event = pipe.FetchEventID<HardEvent::MTE2_S>();
    SetFlag<HardEvent::MTE2_S>(event);
    WaitFlag<HardEvent::MTE2_S>(event);
    int32_t word = (scalar.GetValue(0) & 0x7fffffffU) ? 0x01010101 : 0;
    auto localOut = outQueue.AllocTensor<int32_t>();
    Duplicate(localOut, word, (count + 3) / 4);
    outQueue.EnQue(localOut);
    localOut = outQueue.DeQue<int32_t>();
    if (count % 32 == 0) DataCopy(destination, localOut, count / 4);
    else DataCopyPad(destination, localOut, DataCopyExtParams{1, count, 0, 0, 0});
    outQueue.FreeTensor(localOut);
}

// Keep the same FP32-to-BF16 rounding and packed lane order as CastBytes.
__aicore__ inline void NarrowWindow(__ubuf__ float* floats, __ubuf__ bfloat16_t* halves,
                                   uint16_t loops) {
    __VEC_SCOPE__ {
        // Two independent lanes keep the conversion and packed store
        // of one FP32 vector off the next vector's load dependency.
        Reg::RegTensor<float> a0, a1;
        Reg::RegTensor<bfloat16_t> b0, b1;
        auto mask = Reg::CreateMask<float>();
        for (uint16_t i = 0; i < loops; ++i) {
            Reg::LoadAlign(a0, floats + i * 128);
            Reg::LoadAlign(a1, floats + i * 128 + 64);
            Reg::Cast<bfloat16_t, float, ScaleNarrow>(b0, a0, mask);
            Reg::Cast<bfloat16_t, float, ScaleNarrow>(b1, a1, mask);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(
                halves + i * 128, b0, mask);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(
                halves + i * 128 + 64, b1, mask);
        }
    }
}

extern "C" __global__ __aicore__ void narrow_overlap(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 203136 / (6 * 128) * 128;
    static_assert(capacity * (sizeof(float) + sizeof(bfloat16_t)) <= 203136);
    LocalTensor<uint16_t> a(TPosition::VECIN, 0, capacity * 2);
    LocalTensor<uint16_t> b(TPosition::VECOUT, capacity * sizeof(float), capacity);
    auto src = (__ubuf__ float*)a.GetPhyAddr();
    auto dst = (__ubuf__ bfloat16_t*)b.GetPhyAddr();
    GlobalTensor<uint16_t> x;
    x.SetGlobalBuffer((__gm__ uint16_t*)input);
    x.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    // Split only at register-pair boundaries. The suffix receives any
    // odd pair. Source offsets and lengths below count 16-bit words.
    const uint16_t pairs = count / 128;
    const uint16_t first = pairs / 2;
    const uint16_t second = pairs - first;
    const uint32_t midpoint = uint32_t(first) * 128;
    const uint32_t firstWords = midpoint * 2;
    const uint32_t outBytes = count * sizeof(bfloat16_t);
    DataCopy(a, x, firstWords);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(a[firstWords], x[firstWords], (count - midpoint) * 2);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    NarrowWindow(src, dst, first);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    NarrowWindow(src + midpoint, dst + midpoint, second);
    // Both vector operations write adjacent, disjoint regions. Drain
    // them together with one V-to-MTE3 dependency after the last store.
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<uint16_t> y;
    y.SetGlobalBuffer((__gm__ uint16_t*)output);
    y.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(y, b, outBytes / 2);
}
