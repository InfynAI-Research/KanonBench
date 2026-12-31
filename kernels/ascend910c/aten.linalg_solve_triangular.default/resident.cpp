#include "kernel_operator.h"
#include "solve_config.h"

using namespace AscendC;

class ResidentSolve {
    static constexpr int32_t kMaxOrder = 64;
    static constexpr int32_t kGapBlocks = 2;
    static constexpr int32_t kPaddedPitch = kTileN + 8 * kGapBlocks;
    static constexpr int32_t kPaddedPanelBytes = kPanelBytes + 32 * kGapBlocks * kMaxOrder;
    static constexpr int32_t kFullRepeats = kTileN / kVectorLanes;
    static constexpr bool kFullEligible = kTileN > 0 && kTileN % kVectorLanes == 0 &&
                                          kFullRepeats >= 1 && kFullRepeats <= 255;
    static_assert(kMaxOrder * kMaxOrder <= kCoeffCapacity &&
                  (kMaxOrder + 1) * (kMaxOrder + 1) > kCoeffCapacity);
    static_assert(2 * kCoeffBytes + 3 * kPaddedPanelBytes < 157286);

    TQue<QuePosition::VECIN, 2> coeffQueue;
    TQue<QuePosition::VECIN, 2> rhsQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    GlobalTensor<float> coeff;
    GlobalTensor<float> rhs;
    GlobalTensor<float> output;
    int32_t order;
    int64_t width;
    int64_t panels;

    struct Panel {
        int64_t coeffOffset;
        int64_t rhsOffset;
        int32_t columns;
    };

    __aicore__ inline Panel Locate(int64_t task) {
        int64_t batch = task / panels;
        int64_t column = (task - batch * panels) * kTileN;
        int64_t remaining = width - column;
        return {batch * order * order, batch * order * width + column,
                static_cast<int32_t>(remaining < kTileN ? remaining : kTileN)};
    }

    __aicore__ inline void Prefetch(Panel panel) {
        auto localCoeff = coeffQueue.AllocTensor<float>();
        DataCopy(localCoeff, coeff[panel.coeffOffset], order * order);
        coeffQueue.EnQue(localCoeff);
        auto localRhs = rhsQueue.AllocTensor<float>();
        const bool padded = kFullEligible && panel.columns == kTileN;
        if (!padded && width == panel.columns) {
            DataCopy(localRhs, rhs[panel.rhsOffset], order * panel.columns);
        } else {
            DataCopyParams params{static_cast<uint16_t>(order),
                                  static_cast<uint16_t>(panel.columns / 8),
                                  static_cast<uint16_t>((width - panel.columns) / 8),
                                  static_cast<uint16_t>(padded ? kGapBlocks : 0)};
            DataCopy(localRhs, rhs[panel.rhsOffset], params);
        }
        rhsQueue.EnQue(localRhs);
    }

    __aicore__ inline void Store(Panel panel) {
        auto solved = outputQueue.DeQue<float>();
        const bool padded = kFullEligible && panel.columns == kTileN;
        if (!padded && width == panel.columns) {
            DataCopy(output[panel.rhsOffset], solved, order * panel.columns);
        } else {
            DataCopyParams params{static_cast<uint16_t>(order),
                                  static_cast<uint16_t>(panel.columns / 8),
                                  static_cast<uint16_t>(padded ? kGapBlocks : 0),
                                  static_cast<uint16_t>((width - panel.columns) / 8)};
            DataCopy(output[panel.rhsOffset], solved, params);
        }
        outputQueue.FreeTensor(solved);
    }

    template <bool explicitRepeat>
    __aicore__ inline void UpdateRow(LocalTensor<float> destination, LocalTensor<float> source,
                                    float factor, int32_t columns, uint8_t repeats,
                                    const UnaryRepeatParams &params) {
        if constexpr (explicitRepeat) {
            AscendC::Axpy<float, float, false>(destination, source, factor,
                                              MASK_PLACEHOLDER, repeats, params);
        } else {
            AscendC::Axpy<float, float>(destination, source, factor, columns);
        }
    }

    template <bool explicitRepeat, int32_t panelWidth = 0>
    __aicore__ inline void SolvePivots(LocalTensor<float> localCoeff, LocalTensor<float> solved,
                                      int32_t runtimeColumns, uint8_t runtimeRepeats) {
        const int32_t columns = panelWidth > 0 ? panelWidth : runtimeColumns;
        const int32_t pitch = kFullEligible && panelWidth == kTileN ? kPaddedPitch : columns;
        const uint8_t repeats = panelWidth > 0
                                    ? static_cast<uint8_t>(panelWidth / kVectorLanes)
                                    : runtimeRepeats;
        const UnaryRepeatParams params{1, 1, 8, 8};
        for (int32_t previous = 0; previous + 1 < order; ++previous) {
            auto source = solved[previous * pitch];
            int32_t row = previous + 1;
            for (; row + 7 < order; row += 8) {
                const float factor0 = -localCoeff.GetValue(row * order + previous);
                const float factor1 = -localCoeff.GetValue((row + 1) * order + previous);
                const float factor2 = -localCoeff.GetValue((row + 2) * order + previous);
                const float factor3 = -localCoeff.GetValue((row + 3) * order + previous);
                const float factor4 = -localCoeff.GetValue((row + 4) * order + previous);
                const float factor5 = -localCoeff.GetValue((row + 5) * order + previous);
                const float factor6 = -localCoeff.GetValue((row + 6) * order + previous);
                const float factor7 = -localCoeff.GetValue((row + 7) * order + previous);
                UpdateRow<explicitRepeat>(solved[row * pitch], source, factor0, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 1) * pitch], source, factor1, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 2) * pitch], source, factor2, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 3) * pitch], source, factor3, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 4) * pitch], source, factor4, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 5) * pitch], source, factor5, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 6) * pitch], source, factor6, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 7) * pitch], source, factor7, columns, repeats, params);
            }
            for (; row + 3 < order; row += 4) {
                const float factor0 = -localCoeff.GetValue(row * order + previous);
                const float factor1 = -localCoeff.GetValue((row + 1) * order + previous);
                const float factor2 = -localCoeff.GetValue((row + 2) * order + previous);
                const float factor3 = -localCoeff.GetValue((row + 3) * order + previous);
                UpdateRow<explicitRepeat>(solved[row * pitch], source, factor0, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 1) * pitch], source, factor1, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 2) * pitch], source, factor2, columns, repeats, params);
                UpdateRow<explicitRepeat>(solved[(row + 3) * pitch], source, factor3, columns, repeats, params);
            }
            for (; row < order; ++row) {
                UpdateRow<explicitRepeat>(solved[row * pitch], source,
                                          -localCoeff.GetValue(row * order + previous),
                                          columns, repeats, params);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Solve(LocalTensor<float> localCoeff,
                                LocalTensor<float> localRhs, int32_t columns) {
        auto solved = outputQueue.AllocTensor<float>();
        const bool padded = kFullEligible && columns == kTileN;
        Muls(solved, localRhs, 1.0f, order * (padded ? kPaddedPitch : columns));
        PipeBarrier<PIPE_V>();
        rhsQueue.FreeTensor(localRhs);
        const int32_t repeats = columns / kVectorLanes;
        if (columns > 0 && columns % kVectorLanes == 0 && repeats >= 1 && repeats <= 255) {
            SetMaskNorm();
            SetVectorMask<float, MaskMode::NORMAL>(kVectorLanes);
            if (padded) {
                SolvePivots<true, kTileN>(localCoeff, solved, kTileN,
                                         static_cast<uint8_t>(kFullRepeats));
            } else {
                SolvePivots<true>(localCoeff, solved, columns, static_cast<uint8_t>(repeats));
            }
            SetMaskNorm();
            ResetMask();
        } else {
            SolvePivots<false>(localCoeff, solved, columns, 0);
        }
        coeffQueue.FreeTensor(localCoeff);
        outputQueue.EnQue(solved);
    }

public:
    __aicore__ inline void Run(TPipe &pipe, GM_ADDR matrix, GM_ADDR right, GM_ADDR result,
                              int32_t matrixOrder, int64_t rhsWidth, int64_t tasks) {
        order = matrixOrder;
        width = rhsWidth;
        panels = 1 + (width - 1) / kTileN;
        coeff.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(matrix));
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(right));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(result));
        pipe.InitBuffer(coeffQueue, 2, kCoeffBytes);
        pipe.InitBuffer(rhsQueue, 2, kPaddedPanelBytes);
        pipe.InitBuffer(outputQueue, 1, kPaddedPanelBytes);
        int64_t task = GetBlockIdx();
        int64_t step = GetBlockNum();
        if (task >= tasks) return;
        Panel panel = Locate(task);
        Prefetch(panel);
        auto ready = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
        while (task < tasks) {
            auto localCoeff = coeffQueue.DeQue<float>();
            auto localRhs = rhsQueue.DeQue<float>();
            SetFlag<HardEvent::MTE2_S>(ready);
            Panel next = panel;
            if (task + step < tasks) {
                next = Locate(task + step);
                Prefetch(next);
            }
            WaitFlag<HardEvent::MTE2_S>(ready);
            Solve(localCoeff, localRhs, panel.columns);
            Store(panel);
            panel = next;
            task += step;
        }
    }
};

extern "C" __global__ __aicore__ void resident_solve(
    GM_ADDR matrix, GM_ADDR right, GM_ADDR result, int32_t order, int64_t width, int64_t tasks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    ResidentSolve solver;
    solver.Run(pipe, matrix, right, result, order, width, tasks);
}
