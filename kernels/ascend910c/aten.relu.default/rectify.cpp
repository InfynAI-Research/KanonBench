#include "kernel_operator.h"
#include "rectify_config.h"

using namespace AscendC;

// BF16 words in signed order have just one interval to clear, [-32767,-128].
// -32768 is negative zero and [-127,-1] encodes negative NaNs. All retained
// words are copied bit for bit; even signaling NaNs never enter a float ALU.
template<uint32_t capacity, bool streaming>
__aicore__ inline void rectify(GM_ADDR input, GM_ADDR output, uint64_t first,
                               uint32_t live, uint32_t slot, bool reuse, bool again) {
    constexpr uint32_t bytes = capacity * sizeof(int16_t);
    static_assert(10 * bytes <= 192u * 1024u, "UB allocation exceeds the core budget");
    GlobalTensor<int16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(input) + first, live);
    if constexpr (!streaming) {
        // The single-tile kernel reads every source block only once.
        src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(output) + first, live);
    // Skew the single-tile UB layout by whole vectors. Its unused second
    // input slot holds the mask, keeping all binary sources one pitch apart.
    constexpr uint32_t pitch = streaming ? bytes : bytes + 3u * 256u;
    constexpr uint32_t maskSlot = streaming ? 9u : 1u;
    static_assert((streaming ? 9u : 8u) * pitch + bytes <= 192u * 1024u,
                  "UB layout exceeds the core budget");
    LocalTensor<int16_t> word(TPosition::VECIN, slot * pitch, capacity);
    LocalTensor<int16_t> out(TPosition::VECOUT, (2u + slot) * pitch, capacity);
    LocalTensor<int16_t> limit(TPosition::VECCALC, 4u * pitch, capacity);
    LocalTensor<int16_t> clipped(TPosition::VECCALC, 5u * pitch, capacity);
    LocalTensor<int16_t> zeroTest(TPosition::VECCALC, 6u * pitch, capacity);
    LocalTensor<int16_t> keepTest(TPosition::VECCALC, 7u * pitch, capacity);
    LocalTensor<int16_t> joined(TPosition::VECCALC, 8u * pitch, capacity);
    LocalTensor<int16_t> mask(TPosition::VECCALC, maskSlot * pitch, capacity);
    const TEventID event = static_cast<TEventID>(slot);
    const DataCopyExtParams copy{1, live * 2u, 0, 0, 0};
    if constexpr (streaming) {
        if (reuse) WaitFlag<HardEvent::V_MTE2>(event);
    }
    DataCopyPad(word, src, copy, DataCopyPadExtParams<int16_t>{});
    SetFlag<HardEvent::MTE2_V>(event);
    const UnaryRepeatParams unary{1, 1, 8, 8};
    const BinaryRepeatParams binary{1, 1, 1, 8, 8, 8};
    SetMaskCount();
    SetVectorMask<int16_t, MaskMode::COUNTER>(live);
    if constexpr (streaming) {
        Duplicate<int16_t, false>(limit, int16_t(-128), MASK_PLACEHOLDER, 1, 1, 8);
        WaitFlag<HardEvent::MTE2_V>(event);
        Mins<int16_t, false>(clipped, word, int16_t(0), MASK_PLACEHOLDER, 1, unary);
        PipeBarrier<PIPE_V>();
        Adds<int16_t, false>(zeroTest, clipped, int16_t(32767), MASK_PLACEHOLDER, 1, unary);
        Sub<int16_t, false>(keepTest, limit, clipped, MASK_PLACEHOLDER, 1, binary);
        PipeBarrier<PIPE_V>();
        Or<int16_t, false>(joined, zeroTest, keepTest, MASK_PLACEHOLDER, 1, binary);
        PipeBarrier<PIPE_V>();
        ShiftRight<int16_t, false>(mask, joined, int16_t(15), MASK_PLACEHOLDER, 1, unary, false);
    } else {
        // The signed BF16 words to clear are -32767..-128. After the
        // modular decrement they occupy -32768..-129. The other words,
        // including negative zero and both NaN signs, must survive as bits.
        Duplicate<int16_t, false>(limit, int16_t(129), MASK_PLACEHOLDER, 1, 1, 8);
        WaitFlag<HardEvent::MTE2_V>(event);
        Adds<int16_t, false>(zeroTest, word, int16_t(-1), MASK_PLACEHOLDER, 1, unary);
        PipeBarrier<PIPE_V>();
        Mins<int16_t, false>(clipped, zeroTest, int16_t(-128), MASK_PLACEHOLDER, 1, unary);
        PipeBarrier<PIPE_V>();
        // This integer addition is in [-32639, 1]. Its nonnegative
        // part is a binary gate. No BF16 payload enters a floating ALU.
        AddRelu<int16_t, false>(keepTest, clipped, limit, MASK_PLACEHOLDER, 1, binary);
    }
    PipeBarrier<PIPE_V>();
    if constexpr (streaming) {
        if (reuse) WaitFlag<HardEvent::MTE3_V>(event);
    }
    if constexpr (streaming) {
        And<int16_t, false>(out, word, mask, MASK_PLACEHOLDER, 1, binary);
    } else {
        Mul<int16_t, false>(out, word, keepTest, MASK_PLACEHOLDER, 1, binary);
    }
    if constexpr (streaming) {
        if (again) SetFlag<HardEvent::V_MTE2>(event);
    }
    SetFlag<HardEvent::V_MTE3>(event);
    SetMaskNorm();
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(event);
    DataCopyPad(dst, out, copy);
    if constexpr (streaming) {
        if (again) SetFlag<HardEvent::MTE3_V>(event);
    }
}

// One 8 KiB tile per active core, including any unaligned last tile.
extern "C" __global__ __aicore__ void rectify_tile(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t first = GetBlockIdx() * kShortWords;
    const uint32_t live = count - first < kShortWords ? count - first : kShortWords;
    rectify<kShortWords, false>(input, output, first, live, 0, false, false);
}

// Larger tensors use disjoint grid-stride tiles and two DMA slots. Each
// deferred event has a consumer exactly two iterations later on this core.
extern "C" __global__ __aicore__ void rectify_stream(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = kStreamWords;
    const uint64_t step = static_cast<uint64_t>(GetBlockNum()) * tile;
    uint32_t iteration = 0;
    for (uint64_t first = static_cast<uint64_t>(GetBlockIdx()) * tile; first < count;
         first += step, ++iteration) {
        const uint32_t live = count - first < tile ? static_cast<uint32_t>(count - first) : tile;
        rectify<tile, true>(input, output, first, live, iteration & 1u, iteration >= 2,
                            first + 2 * step < count);
    }
}
