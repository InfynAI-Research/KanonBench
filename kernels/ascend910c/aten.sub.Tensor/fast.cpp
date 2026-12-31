#include "kernel_operator.h"
using namespace AscendC;

template<class T, uint32_t capacity>
__aicore__ inline void runRows(GM_ADDR x, GM_ADDR y, GM_ADDR dst, int64_t width, int64_t pitch,
                               int64_t tasks, int64_t groups, uint32_t tile) {
    constexpr uint32_t bytes = capacity * sizeof(T);
    LocalTensor<T> a(TPosition::VECIN, 0, capacity);
    LocalTensor<T> b(TPosition::VECIN, bytes, capacity);
    LocalTensor<T> out(TPosition::VECOUT, 2 * bytes, capacity);
    GlobalTensor<T> left, right, result;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    right.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst));
    // A single continuous wave has no row decomposition or UB reuse.
    if (groups == tasks && tasks <= static_cast<int64_t>(GetBlockNum())) {
        const int64_t core = static_cast<int64_t>(GetBlockIdx());
        if (core >= tasks) return;
        const int64_t offset = core * tile;
        const int64_t remaining = width - offset;
        const uint32_t live = remaining < tile ? static_cast<uint32_t>(remaining) : tile;
        const DataCopyExtParams copy{1, static_cast<uint32_t>(live * sizeof(T)), 0, 0, 0};
        DataCopyPad(a, left[offset], copy, DataCopyPadExtParams<T>{});
        DataCopyPad(b, right[offset], copy, DataCopyPadExtParams<T>{});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(T) == 2) {
            LocalTensor<float> l(TPosition::VECCALC, 3 * bytes, capacity);
            LocalTensor<float> r(TPosition::VECCALC, 5 * bytes, capacity);
            Cast(l, a, RoundMode::CAST_NONE, live);
            Cast(r, b, RoundMode::CAST_NONE, live);
            PipeBarrier<PIPE_V>();
            Sub(l, l, r, live);
            PipeBarrier<PIPE_V>();
            Cast(out, l, RoundMode::CAST_RINT, live);
        } else {
            Sub(out, a, b, live);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(result[offset], out, copy);
        return;
    }
    for (int64_t job = GetBlockIdx(); job < tasks; job += GetBlockNum()) {
        const int64_t row = job / groups;
        const int64_t col = (job - row * groups) * tile;
        const int64_t offset = row * width + col;
        const uint32_t live = width - col < tile ? width - col : tile;
        const DataCopyExtParams copy{1, static_cast<uint32_t>(live * sizeof(T)), 0, 0, 0};
        DataCopyPad(a, left[row * pitch + col], copy, DataCopyPadExtParams<T>{});
        DataCopyPad(b, right[offset], copy, DataCopyPadExtParams<T>{});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(T) == 2) {
            LocalTensor<float> l(TPosition::VECCALC, 3 * bytes, capacity);
            LocalTensor<float> r(TPosition::VECCALC, 5 * bytes, capacity);
            Cast(l, a, RoundMode::CAST_NONE, live);
            Cast(r, b, RoundMode::CAST_NONE, live);
            PipeBarrier<PIPE_V>();
            Sub(l, l, r, live);
            PipeBarrier<PIPE_V>();
            Cast(out, l, RoundMode::CAST_RINT, live);
        } else {
            Sub(out, a, b, live);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(result[offset], out, copy);
        if (job + GetBlockNum() < tasks) PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void fp_rows(GM_ADDR x, GM_ADDR y, GM_ADDR dst,
    int64_t width, int64_t pitch, int64_t tasks, int64_t groups, uint32_t tile) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    runRows<float, 8192>(x, y, dst, width, pitch, tasks, groups, tile);
}

extern "C" __global__ __aicore__ void bf_rows(GM_ADDR x, GM_ADDR y, GM_ADDR dst,
    int64_t width, int64_t pitch, int64_t tasks, int64_t groups, uint32_t tile) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    runRows<bfloat16_t, 2048>(x, y, dst, width, pitch, tasks, groups, tile);
}

extern "C" __global__ __aicore__ void fp_expand(GM_ADDR x, GM_ADDR y, GM_ADDR dst,
    int64_t width, int64_t pitch, int64_t tasks, int64_t groups) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 4096;
    LocalTensor<float> one(TPosition::VECIN, 0, 8);
    LocalTensor<float> rhs(TPosition::VECIN, 256, tile);
    LocalTensor<float> lhs(TPosition::VECCALC, 256+tile*4, tile);
    LocalTensor<float> out(TPosition::VECOUT, 256+tile*8, tile);
    GlobalTensor<float> left, right, result;
    left.SetGlobalBuffer((__gm__ float*)x);
    right.SetGlobalBuffer((__gm__ float*)y);
    result.SetGlobalBuffer((__gm__ float*)dst);
    for (int64_t job = GetBlockIdx(); job < tasks; job += GetBlockNum()) {
        const int64_t row = job / groups;
        const int64_t col = (job % groups)*tile;
        const int64_t first = row*width+col;
        const uint32_t n = width-col < tile ? width-col : tile;
        const DataCopyExtParams bytes{1,n*4u,0,0,0};
        DataCopyPad(one,left[row*pitch],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<float>{});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        DataCopyPad(rhs,right[first],bytes,DataCopyPadExtParams<float>{});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const float v = one.GetValue(0);
        Duplicate(lhs,v,n);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        Sub(out,lhs,rhs,n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(result[first],out,bytes);
        if (job + GetBlockNum() < tasks) PipeBarrier<PIPE_ALL>();
    }
}
