#pragma once
// Only split the FP32 side of each transfer. During narrowing the second
// input read overlaps the first conversion. During widening the first
// output write can run as soon as the first half is ready.
template<class S, class D, RoundMode rounding, bool fixedHead = false, bool single = false>
__aicore__ inline void cast_edge(GM_ADDR source, GM_ADDR target, uint32_t repeats) {
    constexpr uint32_t cap = 4096;
    const uint32_t halfCount = fixedHead ? cap / 2 : repeats * 64;
    const uint32_t perCore = fixedHead ? repeats * 64 : halfCount * 2;
    const uint32_t tailCount = perCore - halfCount;
    uint32_t first = 0;
    if constexpr (!single) first = GetBlockIdx() * perCore;
    GlobalTensor<S> src;
    GlobalTensor<D> dst;
    src.SetGlobalBuffer((__gm__ S*)source + first, perCore);
    dst.SetGlobalBuffer((__gm__ D*)target + first, perCore);
    // Leave the byte offset within each 64 KiB bank set unchanged.
    // Assign the FP32 transfers to consecutive sets so the two active
    // DMA slices and the contiguous BF16 vector have disjoint banks.
    constexpr uint32_t slab = 64u * 1024u;
    constexpr bool narrowing = sizeof(S) == 4;
    constexpr uint32_t inputGap = narrowing ? 64u + slab / sizeof(S) : 0u;
    constexpr uint32_t outputGap = narrowing ? 0u : 64u + slab / sizeof(D);
    constexpr uint32_t base = cap * sizeof(S) + (narrowing ? 512u : 256u);
    constexpr uint32_t outputStart = base + (narrowing ? 2u : 1u) * slab;
    static_assert((cap + inputGap) * sizeof(S) <= outputStart);
    static_assert(outputStart + (cap + outputGap) * sizeof(D) <= 192u * 1024u);
    LocalTensor<S> x(TPosition::VECIN, 0, cap + inputGap);
    LocalTensor<D> y(TPosition::VECOUT, outputStart, cap + outputGap);
    if constexpr (sizeof(S) == 4) {
        DataCopy(x, src, halfCount);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(x[halfCount + inputGap], src[halfCount], tailCount);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    } else {
        DataCopy(x, src, perCore);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    SetMaskNorm();
    SetVectorMask<float>(0, ~uint64_t{0});
    const UnaryRepeatParams strides{1, 1, uint8_t(2 * sizeof(D)), uint8_t(2 * sizeof(S))};
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast<D, S, false>(y, x, rounding, uint64_t(64), uint8_t(halfCount / 64), strides);
    if constexpr (sizeof(S) == 4) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    } else {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(dst, y, halfCount);
    }
    Cast<D, S, false>(y[halfCount + outputGap], x[halfCount + inputGap], rounding, uint64_t(64), uint8_t(tailCount / 64), strides);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    if constexpr (sizeof(S) == 4) DataCopy(dst, y, perCore);
    else DataCopy(dst[halfCount], y[halfCount + outputGap], tailCount);
}

