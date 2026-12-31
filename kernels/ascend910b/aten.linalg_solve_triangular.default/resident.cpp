#include "kernel_operator.h"
#include "solve_config.h"

using namespace AscendC;

namespace {
constexpr int32_t kBlock = 32 / sizeof(float);
constexpr int32_t kPivots = kBlock;
constexpr int32_t kPitch = kVectorLanes;
constexpr int32_t kMaxOrder = kCoeffCapacity / kPitch;
static_assert(kPitch % kBlock == 0 && kMaxOrder <= kPitch && kMaxOrder % kPivots == 0);
static_assert(kTileN % kVectorLanes == 0 && kTileN * kMaxOrder <= kPanelCapacity);
static_assert(kPivots * kPitch * kBlock <= kCoeffCapacity);
static_assert(3 * kCoeffBytes + kPanelBytes <= 160 * 1024);

// Gather offsets are byte addresses. For pivot p and destination p+1+j,
// the required coefficient is A[p+1+j, p]. Inactive entries of a broadcast
// group are clamped to the final valid word before issuing the gather.
__aicore__ inline void BuildOffsets(LocalTensor<uint32_t> offsets, int32_t order) {
    const int32_t wordBytes = sizeof(float);
    for (int32_t j = 0; j < kBlock; ++j) {
        offsets.SetValue(j, static_cast<uint32_t>(wordBytes * (j + 1) * order));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    auto words = offsets.ReinterpretCast<int32_t>();
    for (int32_t n = kBlock; n < kPitch; n *= 2) {
        Adds(words[n], words, wordBytes * order * n, n);
        PipeBarrier<PIPE_V>();
    }
    for (int32_t n = 1; n < kMaxOrder; n *= 2) {
        Adds(words[n * kPitch], words, wordBytes * (order + 1) * n, n * kPitch);
        PipeBarrier<PIPE_V>();
    }
    Mins(words, words, wordBytes * (order * order - 1), order * kPitch);
    PipeBarrier<PIPE_V>();
}

template <bool Tail>
__aicore__ inline void SolvePanel(LocalTensor<float> matrix, LocalTensor<float> rhs,
                                 LocalTensor<float> pivots, LocalTensor<uint32_t> offsets,
                                 int32_t order, int32_t columns, int32_t pitch) {
    Muls(matrix, matrix, -1.0f, order * order);
    PipeBarrier<PIPE_V>();
    Gather(pivots, matrix, offsets, 0u, static_cast<uint32_t>(order * kPitch));
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    SetVectorMask<float>(kVectorLanes);
    const BinaryRepeatParams strides{1, 1, 0, static_cast<uint8_t>(pitch / kBlock), 0, 1};
    for (int32_t base = 0; base < order - 1; base += kPivots) {
        // The original matrix is dead after Gather. Reuse its entire UB
        // buffer for eight pivots, with one 32-byte broadcast per factor.
        if constexpr (Tail) SetVectorMask<float>(kVectorLanes);
        Brcb(matrix, pivots[base * kPitch], kPitch, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int32_t s = 0; s < kPivots; ++s) {
            const int32_t pivot = base + s;
            const int32_t active = order - 1 - pivot;
            if (active > 0) {
                for (int32_t col = 0; col < pitch; col += kVectorLanes) {
                    if constexpr (Tail) {
                        const int32_t remaining = columns - col;
                        SetVectorMask<float>(static_cast<uint64_t>(
                            remaining < kVectorLanes ? remaining : kVectorLanes));
                    }
                    MulAddDst<float, float, false>(
                        rhs[(pivot + 1) * pitch + col], rhs[pivot * pitch + col],
                        matrix[s * kPitch * kBlock], MASK_PLACEHOLDER,
                        static_cast<uint8_t>(active), strides);
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }
    ResetMask();
}
}

extern "C" __global__ __aicore__ void resident_solve(
    GM_ADDR matrix, GM_ADDR right, GM_ADDR result, int32_t order, int64_t width,
    int64_t tasks, int32_t panelWidth) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t panels = 1 + (width - 1) / panelWidth;
    const int64_t cores = GetBlockNum();
    GlobalTensor<float> coeffGm, rhsGm, outGm;
    coeffGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matrix));
    rhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(right));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(result));
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 3 * kCoeffBytes + kPanelBytes);
    auto coeff = storage.Get<float>();
    auto rows = coeff[kCoeffCapacity];
    auto gathered = coeff[kCoeffCapacity + kPanelCapacity];
    auto offsets = coeff[2 * kCoeffCapacity + kPanelCapacity].ReinterpretCast<uint32_t>();
    BuildOffsets(offsets, order);
    for (int64_t t = GetBlockIdx(); t < tasks; t += cores) {
        const int64_t batch = t / panels;
        const int64_t first = (t - batch * panels) * panelWidth;
        const int32_t columns = width - first < panelWidth ? static_cast<int32_t>(width - first) : panelWidth;
        const int32_t pitch = (columns + kVectorLanes - 1) / kVectorLanes * kVectorLanes;
        const int64_t rhsOffset = batch * order * width + first;
        const uint16_t blocks = static_cast<uint16_t>(columns / kBlock);
        const uint16_t gmGap = static_cast<uint16_t>((width - columns) / kBlock);
        const uint16_t ubGap = static_cast<uint16_t>((pitch - columns) / kBlock);
        const DataCopyParams load{static_cast<uint16_t>(order), blocks, gmGap, ubGap};
        const DataCopyParams store{static_cast<uint16_t>(order), blocks, ubGap, gmGap};
        if (t >= cores) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        DataCopy(coeff, coeffGm[batch * order * order], order * order);
        DataCopy(rows, rhsGm[rhsOffset], load);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (pitch == columns) {
            SolvePanel<false>(coeff, rows, gathered, offsets, order, columns, pitch);
        } else {
            SolvePanel<true>(coeff, rows, gathered, offsets, order, columns, pitch);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[rhsOffset], rows, store);
        if (t + cores < tasks) SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}
