#include "kernel_operator.h"
using namespace AscendC;
#include "panels.h"

template<bool widen, bool single>
__global__ __aicore__ void fixed_edge(GM_ADDR source, GM_ADDR dest, uint32_t vectors) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if constexpr (widen)
        cast_edge<bfloat16_t, float, RoundMode::CAST_NONE, true, single>(source, dest, vectors);
    else
        cast_edge<float, bfloat16_t, RoundMode::CAST_RINT, true, single>(source, dest, vectors);
}

// Static local layout for full BF16 pages. The two-page path uses the
// existing split on the FP32 side, keeping the same overlap as cast_edge.
template<class S, class D, RoundMode rounding, bool paired, bool single>
__aicore__ inline void whole_pages(GM_ADDR source, GM_ADDR dest) {
    constexpr uint32_t items = 4096 / sizeof(bfloat16_t);
    if constexpr (paired) {
        cast_edge<S,D,rounding,true,single>(source, dest, 2 * items / 64);
    } else {
        const uint32_t first = single ? 0u : uint32_t(GetBlockIdx()) * items;
        GlobalTensor<S> src;
        src.SetGlobalBuffer((__gm__ S*)source + first);
        LocalTensor<S> x(TPosition::VECIN, 0, items);
        DataCopy(x, src, items);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        GlobalTensor<D> dst;
        dst.SetGlobalBuffer((__gm__ D*)dest + first);
        LocalTensor<D> y(TPosition::VECOUT, items * sizeof(S), items);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(y, x, rounding, items);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(dst, y, items);
    }
}

template<bool up, bool paired, bool single>
__global__ __aicore__ void cast_full_pages(GM_ADDR source, GM_ADDR dest) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if constexpr (up)
        whole_pages<bfloat16_t, float, RoundMode::CAST_NONE, paired, single>(source, dest);
    else
        whole_pages<float, bfloat16_t, RoundMode::CAST_RINT, paired, single>(source, dest);
}

extern "C" bool try_panels(void* stream, uint8_t* source, uint8_t* dest, uint32_t count,
                            uint32_t mode, uint32_t blocks, uint32_t span, bool aligned) {
    constexpr uint32_t bfPage = 4096 / sizeof(uint16_t);
    if (mode < 2 && aligned && (blocks == 1 || span > bfPage) &&
        blocks * span == count && count <= 16384 &&
        span <= 2 * bfPage && span % bfPage == 0) {
        if (mode == 0) {
            if (span > bfPage) {
                if (blocks == 1) cast_full_pages<true,true,true><<<1, nullptr, stream>>>(source, dest);
                else cast_full_pages<true,true,false><<<blocks, nullptr, stream>>>(source, dest);
            } else {
                cast_full_pages<true,false,true><<<1, nullptr, stream>>>(source, dest);
            }
        } else {
            if (span > bfPage) {
                if (blocks == 1) cast_full_pages<false,true,true><<<1, nullptr, stream>>>(source, dest);
                else cast_full_pages<false,true,false><<<blocks, nullptr, stream>>>(source, dest);
            } else {
                cast_full_pages<false,false,true><<<1, nullptr, stream>>>(source, dest);
            }
        }
        return true;
    }
    if (mode < 2 && aligned && count <= 16384 && span > 2048 && span <= 4096 &&
        !(span & 63u) && blocks * span == count) {
        const uint32_t vectors = span / 64;
        if (mode == 0) {
            if (blocks == 1) fixed_edge<true, true><<<1, nullptr, stream>>>(source, dest, vectors);
            else fixed_edge<true, false><<<blocks, nullptr, stream>>>(source, dest, vectors);
        } else {
            if (blocks == 1) fixed_edge<false, true><<<1, nullptr, stream>>>(source, dest, vectors);
            else fixed_edge<false, false><<<blocks, nullptr, stream>>>(source, dest, vectors);
        }
        return true;
    }
    return false;
}
