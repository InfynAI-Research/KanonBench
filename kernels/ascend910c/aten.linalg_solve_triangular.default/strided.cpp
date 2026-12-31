#include "kernel_operator.h"
#include "solve_config.h"

using namespace AscendC;

struct SolveLayout {
    int64_t matrixRow, matrixCol, rhsRow, rhsCol, outRow, outCol;
    int64_t matrixBase, rhsBase, outBase, column;
    int32_t count;

    __aicore__ inline void Decode(__gm__ int64_t *meta, int64_t rank, int64_t task,
                                  int64_t order, int64_t width) {
        matrixRow = meta[0];
        matrixCol = meta[1];
        rhsRow = meta[2];
        rhsCol = meta[3];
        outRow = meta[4];
        outCol = meta[5];
        int64_t panels = 1 + (width - 1) / kVectorLanes;
        int64_t batch = task / panels;
        column = (task % panels) * kVectorLanes;
        count = static_cast<int32_t>(width - column < kVectorLanes ? width - column : kVectorLanes);
        matrixBase = 0;
        rhsBase = column * rhsCol;
        outBase = batch * order * width + column * outCol;
        for (int64_t axis = 0; axis < rank; ++axis) {
            int64_t offset = 6 + 3 * axis;
            int64_t index = batch % meta[offset];
            batch /= meta[offset];
            matrixBase += index * meta[offset + 1];
            rhsBase += index * meta[offset + 2];
        }
    }
};

template <typename Real>
struct Number {
    Real real, imag;
};

template <typename Storage>
__aicore__ inline float LoadScalar(Storage value) {
    return static_cast<float>(value);
}

template <>
__aicore__ inline float LoadScalar<bfloat16_t>(bfloat16_t value) {
    return AscendC::Cast(value);
}

template <typename Storage>
__aicore__ inline Storage StoreScalar(float value) {
    return static_cast<Storage>(value);
}

template <>
__aicore__ inline bfloat16_t StoreScalar<bfloat16_t>(float value) {
    return AscendC::Cast(value);
}

template <typename Storage, typename Real, bool Complex>
__aicore__ inline Number<Real> ReadValue(__gm__ Storage *data, int64_t index,
                                         bool conjugate, bool negate) {
    constexpr int components = Complex ? 2 : 1;
    Real real = LoadScalar<Storage>(data[components * index]);
    Real imag = 0;
    if constexpr (Complex) imag = LoadScalar<Storage>(data[components * index + 1]);
    return {negate ? -real : real, conjugate != negate ? -imag : imag};
}

template <typename Real>
__aicore__ inline Number<Real> DivideComplex(Number<Real> value, Number<Real> diag) {
    Real absReal = diag.real < 0 ? -diag.real : diag.real;
    Real absImag = diag.imag < 0 ? -diag.imag : diag.imag;
    if (absReal >= absImag) {
        Real ratio = diag.imag / diag.real;
        Real divisor = diag.real + ratio * diag.imag;
        return {(value.real + ratio * value.imag) / divisor,
                (value.imag - ratio * value.real) / divisor};
    }
    Real ratio = diag.real / diag.imag;
    Real divisor = diag.imag + ratio * diag.real;
    return {(ratio * value.real + value.imag) / divisor,
            (ratio * value.imag - value.real) / divisor};
}

template <typename Storage, typename Real, bool Complex>
__aicore__ inline void ScalarPanel(GM_ADDR matrix, GM_ADDR right, GM_ADDR result,
                                   const SolveLayout &layout, int64_t order, int32_t flags) {
    auto coeff = reinterpret_cast<__gm__ Storage *>(matrix);
    auto rhs = reinterpret_cast<__gm__ Storage *>(right);
    auto output = reinterpret_cast<__gm__ Storage *>(result);
    constexpr int components = Complex ? 2 : 1;
    const bool upper = flags & 1;
    const int64_t direction = upper ? -1 : 1;
    const int64_t first = upper ? order - 1 : 0;
    for (int32_t lane = 0; lane < layout.count; ++lane) {
        int64_t rhsBase = layout.rhsBase + lane * layout.rhsCol;
        int64_t outBase = layout.outBase + lane * layout.outCol;
        for (int64_t step = 0; step < order; ++step) {
            int64_t row = first + step * direction;
            int64_t rowBase = layout.matrixBase + row * layout.matrixRow;
            auto value = ReadValue<Storage, Real, Complex>(rhs, rhsBase + row * layout.rhsRow,
                                                           flags & 8, flags & 32);
            for (int64_t prior = 0; prior < step; ++prior) {
                int64_t previous = first + prior * direction;
                auto factor = ReadValue<Storage, Real, Complex>(coeff,
                    rowBase + previous * layout.matrixCol, flags & 4, flags & 16);
                auto solved = ReadValue<Storage, Real, Complex>(output,
                    outBase + previous * layout.outRow, false, false);
                if constexpr (Complex) {
                    value.real -= factor.real * solved.real - factor.imag * solved.imag;
                    value.imag -= factor.real * solved.imag + factor.imag * solved.real;
                } else {
                    value.real -= factor.real * solved.real;
                }
            }
            if (!(flags & 2)) {
                auto diag = ReadValue<Storage, Real, Complex>(coeff,
                    rowBase + row * layout.matrixCol, flags & 4, flags & 16);
                if constexpr (Complex) value = DivideComplex(value, diag);
                else value.real /= diag.real;
            }
            int64_t target = components * (outBase + row * layout.outRow);
            output[target] = StoreScalar<Storage>(value.real);
            if constexpr (Complex) output[target + 1] = StoreScalar<Storage>(value.imag);
        }
    }
}

class StreamSolve {
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<float> coeff, rhs, output;
    event_t written;

    __aicore__ inline LocalTensor<float> Load(GlobalTensor<float> source, int32_t count) {
        auto local = inputQueue.AllocTensor<float>();
        DataCopyExtParams transfer{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padding{false, 0, 0, 0};
        DataCopyPad(local, source, transfer, padding);
        inputQueue.EnQue(local);
        return inputQueue.DeQue<float>();
    }

public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR matrix, GM_ADDR right, GM_ADDR result) {
        coeff.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(matrix));
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(right));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(result));
        pipe.InitBuffer(inputQueue, 1, kVectorLanes * sizeof(float));
        pipe.InitBuffer(outputQueue, 1, kVectorLanes * sizeof(float));
        pipe.InitBuffer(scratch, kVectorLanes * sizeof(float));
        written = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
    }

    __aicore__ inline void Run(const SolveLayout &layout, int64_t order, int32_t flags) {
        auto product = scratch.Get<float>();
        const int64_t direction = (flags & 1) ? -1 : 1;
        const int64_t first = (flags & 1) ? order - 1 : 0;
        const int32_t count = layout.count;
        const float coeffSign = (flags & 16) ? -1.0f : 1.0f;
        for (int64_t step = 0; step < order; ++step) {
            int64_t row = first + direction * step;
            int64_t rowBase = layout.matrixBase + row * layout.matrixRow;
            auto current = outputQueue.AllocTensor<float>();
            auto source = Load(rhs[layout.rhsBase + row * layout.rhsRow], count);
            Muls(current, source, (flags & 32) ? -1.0f : 1.0f, count);
            PipeBarrier<PIPE_V>();
            inputQueue.FreeTensor(source);
            for (int64_t prior = 0; prior < step; ++prior) {
                int64_t previous = first + direction * prior;
                float factor = coeffSign * coeff.GetValue(rowBase + previous * layout.matrixCol);
                auto solved = Load(output[layout.outBase + previous * layout.outRow], count);
                Muls(product, solved, factor, count);
                PipeBarrier<PIPE_V>();
                inputQueue.FreeTensor(solved);
                Sub(current, current, product, count);
                PipeBarrier<PIPE_V>();
            }
            if (!(flags & 2)) {
                float diag = coeffSign * coeff.GetValue(rowBase + row * layout.matrixCol);
                Duplicate(product, diag, count);
                PipeBarrier<PIPE_V>();
                Div(current, current, product, count);
                PipeBarrier<PIPE_V>();
            }
            outputQueue.EnQue(current);
            auto solved = outputQueue.DeQue<float>();
            DataCopyExtParams transfer{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPad(output[layout.outBase + row * layout.outRow], solved, transfer);
            outputQueue.FreeTensor(solved);
            SetFlag<HardEvent::MTE3_MTE2>(written);
            WaitFlag<HardEvent::MTE3_MTE2>(written);
        }
    }
};

extern "C" __global__ __aicore__ void strided_solve(
    GM_ADDR matrix, GM_ADDR right, GM_ADDR result, GM_ADDR metadata, int64_t order,
    int64_t width, int64_t tasks, int64_t rank, int32_t flags, int32_t kind) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto meta = reinterpret_cast<__gm__ int64_t *>(metadata);
    const bool vectorPath = kind == 0 && meta[3] == 1 && meta[5] == 1;
    TPipe pipe;
    StreamSolve solver;
    if (vectorPath) solver.Init(pipe, matrix, right, result);
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        SolveLayout layout;
        layout.Decode(meta, rank, task, order, width);
        if (vectorPath) solver.Run(layout, order, flags);
        else if (kind == 0) ScalarPanel<float, float, false>(matrix, right, result, layout, order, flags);
        else if (kind == 2) ScalarPanel<float, float, true>(matrix, right, result, layout, order, flags);
        else if (kind == 4) ScalarPanel<half, float, false>(matrix, right, result, layout, order, flags);
        else ScalarPanel<bfloat16_t, float, false>(matrix, right, result, layout, order, flags);
    }
}
