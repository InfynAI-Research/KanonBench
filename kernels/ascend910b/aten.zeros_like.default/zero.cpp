// No scalar GM access. All results reach GM through MTE3, including partial blocks.
#include "kernel_operator.h"
using namespace AscendC;

// Each core owns a disjoint, DMA-aligned span. Replicate one UB fill across
// all its transfers, including a possible final partial DMA block.
extern "C" __global__ __aicore__ void zero_output(GM_ADDR output, uint32_t count, uint32_t span) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 1024;
    const uint32_t start = GetBlockIdx() * span;
    if (start >= count) return;
    const uint32_t size = count - start < span ? count - start : span;
    GlobalTensor<float> dest;
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + start, size);
    LocalTensor<float> zeros(TPosition::VECCALC, 0, capacity);
    // Hoist the small constant fill. Reissue MTE3 transfers from the
    // same immutable UB range without rerunning any vector instructions.
    Duplicate<float>(zeros, 0.0f, static_cast<int32_t>(capacity));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    uint32_t pos = 0;
    for (; pos + 4 * capacity <= size; pos += 4 * capacity) {
        DataCopy(dest[pos], zeros, capacity);
        DataCopy(dest[pos + capacity], zeros, capacity);
        DataCopy(dest[pos + 2 * capacity], zeros, capacity);
        DataCopy(dest[pos + 3 * capacity], zeros, capacity);
    }
    for (; pos + capacity <= size; pos += capacity) DataCopy(dest[pos], zeros, capacity);
    if (size > pos) DataCopyPad(dest[pos], zeros, DataCopyExtParams{1, (size - pos) * 4, 0, 0, 0});
}


// Transfer exactly one initialized word, avoiding a scalar GM store.
extern "C" __global__ __aicore__ void zero_ub_word(GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<float> word(TPosition::VECOUT, 0, 8);
    word.SetValue(0, 0.0f);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    GlobalTensor<float> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), 1);
    const DataCopyParams exact{1, sizeof(float), 0, 0};
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(dst, word, exact);
}

extern "C" __global__ __aicore__ void fill_tail_first(GM_ADDR out, uint32_t tail, uint32_t tailBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 1024;
    LocalTensor<float> zero(TPosition::VECOUT, 0, capacity);
    Duplicate<float>(zero, 0.0f, static_cast<int32_t>(capacity));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<float> dest;
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), tail + (tailBytes >> 2));
    const DataCopyExtParams last{1, tailBytes, 0, 0, 0};
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(dest[tail], zero, last);
    for (uint32_t pos = 0; pos < tail; pos += capacity) {
        DataCopy(dest[pos], zero, capacity);
    }
}

template<unsigned copies>
__global__ __aicore__ void fill_region(GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t words = copies * 1024u;
    // Use one seed and re-read it for all stores owned by this AIV.
    constexpr uint32_t transfers = copies > 4 ? copies / 2 : (copies > 1 ? 2 : 1);
    constexpr uint32_t seed = words / transfers;
    static_assert(seed * transfers == words && seed <= 2048 && seed % 64 == 0);
    LocalTensor<float> zero(TPosition::VECOUT, 0, seed);
    Duplicate<float>(zero, 0.0f, static_cast<int32_t>(seed));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<float> dest;
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out) + GetBlockIdx() * words, words);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    #pragma unroll
    for (uint32_t i = 0; i < transfers; ++i) DataCopy(dest[i * seed], zero, seed);
}

// Assign neighboring 2 KiB stripes to neighboring cores. Each core issues
// a single 2-D MTE3 descriptor from its private, contiguous zero tile.
template<unsigned pages, bool single>
__global__ __aicore__ void page_stripes(GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t page = 4096 / sizeof(float);
    constexpr uint32_t words = pages * page;
    constexpr uint32_t seed = single ? page : words;
    static_assert(pages >= 1 && pages <= 4 && words <= 4096);
    LocalTensor<float> zero(TPosition::VECOUT, 0, seed);
    Duplicate<float>(zero, 0.0f, static_cast<int32_t>(seed));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<float> dest;
    if constexpr (single) {
        dest.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), words);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        #pragma unroll
        for (uint32_t i = 0; i < pages; ++i) DataCopy(dest[i * page], zero, page);
    } else {
        constexpr uint32_t stripe = page / 2;
        constexpr uint16_t lines = stripe * sizeof(float) / 32;
        const uint32_t cores = GetBlockNum();
        const uint32_t first = GetBlockIdx() * stripe;
        dest.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out) + first, cores * words - first);
        const DataCopyParams layout{static_cast<uint16_t>(pages * 2), lines, 0,
                                    static_cast<uint16_t>((cores - 1) * lines)};
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(dest, zero, layout);
    }
}

template<unsigned pages>
static void run_stripes(uint8_t* ptr, uint32_t blocks, void* stream) {
    if (blocks == 1) {
        page_stripes<pages, true><<<1, nullptr, stream>>>(ptr);
    } else {
        page_stripes<pages, false><<<blocks, nullptr, stream>>>(ptr);
    }
}

extern "C" void launch_zero(void* output, uint32_t count, uint32_t blocks, uint32_t span, void* stream) {
    auto ptr = static_cast<uint8_t*>(output);
    if (count == 1) {
        zero_ub_word<<<1, nullptr, stream>>>(ptr);
        return;
    }
    if (count % 1024u == 0 && count > 0) {
        const uint32_t stripes = count / 1024;
        // Group pages while each private tile fits 16 KiB.
        if (stripes % 4 == 0 && stripes <= 4 * 48) {
            run_stripes<4>(ptr, stripes / 4, stream);
            return;
        }
        if (stripes % 3 == 0 && stripes <= 3 * 48) {
            run_stripes<3>(ptr, stripes / 3, stream);
            return;
        }
        if (stripes <= 48) {
            run_stripes<1>(ptr, stripes, stream);
            return;
        }
        if (stripes % 16 == 0 && stripes <= 16 * 48) {
            fill_region<16><<<stripes / 16, nullptr, stream>>>(ptr);
            return;
        }
    }
    if (blocks == 1 && count > 0) {
        const uint32_t tail = (count - 1u) & ~1023u;
        fill_tail_first<<<1, nullptr, stream>>>(ptr, tail, (count - tail) * 4u);
        return;
    }
    zero_output<<<blocks, nullptr, stream>>>(ptr, count, span);
}
