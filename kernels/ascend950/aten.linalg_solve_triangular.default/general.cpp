#include "kernel_operator.h"

using namespace AscendC;
#define SOLVE_DEVICE __aicore__
#define SOLVE_GLOBAL __gm__
#include "scalar.h"

template<>
__aicore__ inline float convertScalar<float, bfloat16_t>(bfloat16_t value) {
    return AscendC::Cast(value);
}

template<>
__aicore__ inline bfloat16_t convertScalar<bfloat16_t, float>(float value) {
    return AscendC::Cast(value);
}

constexpr int chunk = 64;


template<HardEvent event>
__aicore__ inline void syncPipe() {
    auto id = GetTPipePtr()->FetchEventID(event);
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

class StreamSolve {
    GlobalTensor<float> matrix, input, output;
    TBuf<QuePosition::VECCALC> scratch;
public:
    __aicore__ inline void init(TPipe &pipe, GM_ADDR coeff, GM_ADDR rhs, GM_ADDR dest) {
        matrix.SetGlobalBuffer((__gm__ float*)coeff);
        input.SetGlobalBuffer((__gm__ float*)rhs);
        output.SetGlobalBuffer((__gm__ float*)dest);
        pipe.InitBuffer(scratch, ((chunk + 2) * lanes + chunk) * sizeof(float));
    }

    __aicore__ inline void run(const System &sys) {
        auto accum = scratch.Get<float>();
        auto product = accum[lanes];
        auto solved = accum[2 * lanes];
        auto scales = accum[(chunk + 2) * lanes];
        DataCopyExtParams rowCopy{1, uint32_t(sys.width * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        for (int64_t pos = 0; pos < sys.order; ++pos) {
            int64_t row = sys.index(pos);
            int64_t addrA = sys.baseA + row * sys.rowA, addrB = sys.baseB + row * sys.rowB;
            if (sys.colB == 1) {
                DataCopyPad(accum, input[addrB], rowCopy, pad);
                syncPipe<HardEvent::MTE2_V>();
            } else {
                for (int lane = 0; lane < sys.width; ++lane)
                    accum.SetValue(lane, input.GetValue(addrB + lane * sys.colB));
                syncPipe<HardEvent::S_V>();
            }
            if (sys.flags & 32) Muls(accum, accum, -1.0f, sys.width);
            for (int64_t first = 0; first < pos; first += chunk) {
                int count = pos - first < chunk ? pos - first : chunk;
                int64_t low = sys.flags & 1 ? sys.index(first + count - 1) : first;
                for (int offset = 0; offset < count; ++offset) {
                    DataCopyPad(solved[offset * lanes], output[sys.baseX + (low + offset) * sys.columns], rowCopy, pad);
                    scales.SetValue(offset, matrix.GetValue(addrA + (low + offset) * sys.colA));
                }
                syncPipe<HardEvent::MTE2_V>();
                for (int prev = 0; prev < count; ++prev) {
                    int offset = sys.flags & 1 ? count - 1 - prev : prev;
                    float scale = scales.GetValue(offset);
                    Muls(product, solved[offset * lanes], sys.flags & 16 ? -scale : scale, sys.width);
                    PipeBarrier<PIPE_V>();
                    Sub(accum, accum, product, sys.width);
                    PipeBarrier<PIPE_V>();
                }
                syncPipe<HardEvent::V_MTE2>();
            }
            if (!(sys.flags & 2)) {
                float diagonal = matrix.GetValue(addrA + row * sys.colA);
                Duplicate(product, sys.flags & 16 ? -diagonal : diagonal, sys.width);
                PipeBarrier<PIPE_V>();
                Div(accum, accum, product, sys.width);
            }
            syncPipe<HardEvent::V_MTE3>();
            DataCopyPad(output[sys.baseX + row * sys.columns], accum, rowCopy);
            syncPipe<HardEvent::MTE3_S>();
            syncPipe<HardEvent::S_MTE2>();
        }
    }
};

extern "C" __global__ __aicore__ void general_solve(GM_ADDR coeff, GM_ADDR rhs, GM_ADDR dest, GM_ADDR meta,
    int64_t rank, int64_t order, int64_t columns, int64_t batches, int64_t rowA, int64_t colA,
    int64_t rowB, int64_t colB, int64_t flags, int64_t kind) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    StreamSolve stream;
    if (kind == 0) stream.init(pipe, coeff, rhs, dest);
    System sys{order, columns, rowA, colA, rowB, colB, flags};
    int64_t panels = (columns - 1) / lanes + 1;
    for (int64_t job = GetBlockIdx(); job < batches * panels; job += GetBlockNum()) {
        sys.locate(job, panels, (__gm__ int64_t*)meta, rank);
        switch (kind) {
            case 0: stream.run(sys); break;
            case 2: scalarSolve<float,float,true>(sys, coeff, rhs, dest); break;
            case 4: scalarSolve<half,float>(sys, coeff, rhs, dest); break;
            case 5: scalarSolve<bfloat16_t,float>(sys, coeff, rhs, dest); break;
        }
    }
}
