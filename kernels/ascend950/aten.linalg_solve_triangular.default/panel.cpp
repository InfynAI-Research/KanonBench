#include "kernel_operator.h"
#include "panel.h"

using namespace AscendC;

__simd_vf__ inline void solveFullPanel(__ubuf__ float *triangle, __ubuf__ float *right,
                                      __ubuf__ float *solved, uint16_t order) {
    namespace Reg = AscendC::MicroAPI;
    constexpr int lanes = 64;
    constexpr int segments = panelWidth / lanes;
    Reg::MaskReg mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint16_t row = 0;
    for (; row + 3 < order; row += 4) {
        Reg::RegTensor<float> first[segments], second[segments], third[segments], fourth[segments];
#pragma unroll
        for (int segment = 0; segment < segments; ++segment) {
            Reg::DataCopy(first[segment], right + row * panelWidth + segment * lanes);
            Reg::DataCopy(second[segment], right + (row + 1) * panelWidth + segment * lanes);
            Reg::DataCopy(third[segment], right + (row + 2) * panelWidth + segment * lanes);
            Reg::DataCopy(fourth[segment], right + (row + 3) * panelWidth + segment * lanes);
        }
        for (uint16_t prev = 0; prev < row; ++prev) {
            Reg::RegTensor<float> firstScale, secondScale, thirdScale, fourthScale;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(firstScale, triangle + row * order + prev);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(secondScale, triangle + (row + 1) * order + prev);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(thirdScale, triangle + (row + 2) * order + prev);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(fourthScale, triangle + (row + 3) * order + prev);
#pragma unroll
            for (int segment = 0; segment < segments; ++segment) {
                Reg::RegTensor<float> previous, firstProduct, secondProduct, thirdProduct, fourthProduct;
                Reg::DataCopy(previous, solved + prev * panelWidth + segment * lanes);
                Reg::Mul(firstProduct, previous, firstScale, mask);
                Reg::Mul(secondProduct, previous, secondScale, mask);
                Reg::Mul(thirdProduct, previous, thirdScale, mask);
                Reg::Mul(fourthProduct, previous, fourthScale, mask);
                Reg::Sub(first[segment], first[segment], firstProduct, mask);
                Reg::Sub(second[segment], second[segment], secondProduct, mask);
                Reg::Sub(third[segment], third[segment], thirdProduct, mask);
                Reg::Sub(fourth[segment], fourth[segment], fourthProduct, mask);
            }
        }
        Reg::RegTensor<float> scale10, scale20, scale30, scale21, scale31, scale32;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale10, triangle + (row + 1) * order + row);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale20, triangle + (row + 2) * order + row);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale30, triangle + (row + 3) * order + row);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale21, triangle + (row + 2) * order + row + 1);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale31, triangle + (row + 3) * order + row + 1);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale32, triangle + (row + 3) * order + row + 2);
#pragma unroll
        for (int segment = 0; segment < segments; ++segment) {
            Reg::RegTensor<float> secondProduct, thirdProduct, fourthProduct;
            Reg::Mul(secondProduct, first[segment], scale10, mask);
            Reg::Mul(thirdProduct, first[segment], scale20, mask);
            Reg::Mul(fourthProduct, first[segment], scale30, mask);
            Reg::Sub(second[segment], second[segment], secondProduct, mask);
            Reg::Sub(third[segment], third[segment], thirdProduct, mask);
            Reg::Sub(fourth[segment], fourth[segment], fourthProduct, mask);
            Reg::Mul(thirdProduct, second[segment], scale21, mask);
            Reg::Mul(fourthProduct, second[segment], scale31, mask);
            Reg::Sub(third[segment], third[segment], thirdProduct, mask);
            Reg::Sub(fourth[segment], fourth[segment], fourthProduct, mask);
            Reg::Mul(fourthProduct, third[segment], scale32, mask);
            Reg::Sub(fourth[segment], fourth[segment], fourthProduct, mask);
            Reg::DataCopy(solved + row * panelWidth + segment * lanes, first[segment], mask);
            Reg::DataCopy(solved + (row + 1) * panelWidth + segment * lanes, second[segment], mask);
            Reg::DataCopy(solved + (row + 2) * panelWidth + segment * lanes, third[segment], mask);
            Reg::DataCopy(solved + (row + 3) * panelWidth + segment * lanes, fourth[segment], mask);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
    for (; row + 1 < order; row += 2) {
        Reg::RegTensor<float> first[segments], second[segments];
#pragma unroll
        for (int segment = 0; segment < segments; ++segment) {
            Reg::DataCopy(first[segment], right + row * panelWidth + segment * lanes);
            Reg::DataCopy(second[segment], right + (row + 1) * panelWidth + segment * lanes);
        }
        for (uint16_t prev = 0; prev < row; ++prev) {
            Reg::RegTensor<float> firstScale, secondScale;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(firstScale, triangle + row * order + prev);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(secondScale, triangle + (row + 1) * order + prev);
#pragma unroll
            for (int segment = 0; segment < segments; ++segment) {
                Reg::RegTensor<float> previous, firstProduct, secondProduct;
                Reg::DataCopy(previous, solved + prev * panelWidth + segment * lanes);
                Reg::Mul(firstProduct, previous, firstScale, mask);
                Reg::Mul(secondProduct, previous, secondScale, mask);
                Reg::Sub(first[segment], first[segment], firstProduct, mask);
                Reg::Sub(second[segment], second[segment], secondProduct, mask);
            }
        }
        Reg::RegTensor<float> pairScale;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(pairScale, triangle + (row + 1) * order + row);
#pragma unroll
        for (int segment = 0; segment < segments; ++segment) {
            Reg::RegTensor<float> product;
            Reg::Mul(product, first[segment], pairScale, mask);
            Reg::Sub(second[segment], second[segment], product, mask);
            Reg::DataCopy(solved + row * panelWidth + segment * lanes, first[segment], mask);
            Reg::DataCopy(solved + (row + 1) * panelWidth + segment * lanes, second[segment], mask);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
    if (row < order) {
        Reg::RegTensor<float> accum[segments];
#pragma unroll
        for (int segment = 0; segment < segments; ++segment) {
            Reg::DataCopy(accum[segment], right + row * panelWidth + segment * lanes);
        }
        for (uint16_t prev = 0; prev < row; ++prev) {
            Reg::RegTensor<float> scale;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale, triangle + row * order + prev);
#pragma unroll
            for (int segment = 0; segment < segments; ++segment) {
                Reg::RegTensor<float> previous, product;
                Reg::DataCopy(previous, solved + prev * panelWidth + segment * lanes);
                Reg::Mul(product, previous, scale, mask);
                Reg::Sub(accum[segment], accum[segment], product, mask);
            }
        }
#pragma unroll
        for (int segment = 0; segment < segments; ++segment) {
            Reg::DataCopy(solved + row * panelWidth + segment * lanes, accum[segment], mask);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

class PanelSolver {
    TQue<QuePosition::VECIN, 2> coefficients, rhs;
    TQue<QuePosition::VECOUT, 2> result;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<float> matrix, input, output;
    int32_t order;
    int64_t columns, panels;

    template<bool store>
    __aicore__ inline void transfer(LocalTensor<float> local, int64_t job, int32_t width) {
        int64_t start = job / panels * order * columns + job % panels * panelWidth;
        int64_t gap = (columns - width) / 8;
        if (gap == 0) {
            if constexpr (store) DataCopy(output[start], local, order * width);
            else DataCopy(local, input[start], order * width);
        } else if (gap <= 65535) {
            DataCopyParams params{uint16_t(order), uint16_t(width / 8),
                                  uint16_t(store ? 0 : gap), uint16_t(store ? gap : 0)};
            if constexpr (store) DataCopy(output[start], local, params);
            else DataCopy(local, input[start], params);
        } else {
            for (int row = 0; row < order; ++row) {
                if constexpr (store) DataCopy(output[start + row * columns], local[row * width], width);
                else DataCopy(local[row * width], input[start + row * columns], width);
            }
        }
    }

    __aicore__ inline int32_t load(int64_t job) {
        auto triangle = coefficients.AllocTensor<float>();
        DataCopy(triangle, matrix[job / panels * order * order], order * order);
        coefficients.EnQue(triangle);
        auto right = rhs.AllocTensor<float>();
        int64_t remaining = columns - job % panels * panelWidth;
        int32_t width = remaining < panelWidth ? remaining : panelWidth;
        transfer<false>(right, job, width);
        rhs.EnQue(right);
        return width;
    }

    __aicore__ inline void solve(LocalTensor<float> triangle, LocalTensor<float> right, int32_t width) {
        auto solved = result.AllocTensor<float>();
        if (width == panelWidth && panelWidth % 64 == 0) {
            asc_vf_call<solveFullPanel>((__ubuf__ float *)triangle.GetPhyAddr(),
                                        (__ubuf__ float *)right.GetPhyAddr(),
                                        (__ubuf__ float *)solved.GetPhyAddr(), uint16_t(order));
            result.EnQue(solved);
            return;
        }
        auto accum = scratch.Get<float>();
        auto product = accum[panelWidth];
        for (int row = 0; row < order; ++row) {
            DataCopy(accum, right[row * width], width);
            PipeBarrier<PIPE_V>();
            for (int prev = 0; prev < row; ++prev) {
                float scale = triangle.GetValue(row * order + prev);
                Muls(product, solved[prev * width], scale, width);
                PipeBarrier<PIPE_V>();
                Sub(accum, accum, product, width);
                PipeBarrier<PIPE_V>();
            }
            DataCopy(solved[row * width], accum, width);
            PipeBarrier<PIPE_V>();
        }
        result.EnQue(solved);
    }

public:
    __aicore__ inline void run(TPipe &pipe, GM_ADDR coeff, GM_ADDR values, GM_ADDR dest,
                               int64_t size, int64_t count, int64_t batches) {
        order = size;
        columns = count;
        panels = (count - 1) / panelWidth + 1;
        matrix.SetGlobalBuffer((__gm__ float*)coeff);
        input.SetGlobalBuffer((__gm__ float*)values);
        output.SetGlobalBuffer((__gm__ float*)dest);
        pipe.InitBuffer(coefficients, 2, maxOrder * maxOrder * sizeof(float));
        pipe.InitBuffer(rhs, 2, maxOrder * panelWidth * sizeof(float));
        pipe.InitBuffer(result, 2, maxOrder * panelWidth * sizeof(float));
        pipe.InitBuffer(scratch, 2 * panelWidth * sizeof(float));
        int64_t jobs = batches * panels;
        int64_t step = GetBlockNum();
        int32_t width = load(GetBlockIdx());
        auto ready = pipe.FetchEventID(HardEvent::MTE2_S);
        for (int64_t job = GetBlockIdx(); job < jobs; job += step) {
            auto triangle = coefficients.DeQue<float>();
            auto right = rhs.DeQue<float>();
            SetFlag<HardEvent::MTE2_S>(ready);
            WaitFlag<HardEvent::MTE2_S>(ready);
            int32_t nextWidth = job + step < jobs ? load(job + step) : 0;
            solve(triangle, right, width);
            coefficients.FreeTensor(triangle);
            rhs.FreeTensor(right);
            auto solved = result.DeQue<float>();
            transfer<true>(solved, job, width);
            result.FreeTensor(solved);
            width = nextWidth;
        }
    }
};

extern "C" __global__ __aicore__ void panel_solve(GM_ADDR coeff, GM_ADDR values, GM_ADDR dest,
                                                  int64_t order, int64_t columns, int64_t batches) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    PanelSolver solver;
    solver.run(pipe, coeff, values, dest, order, columns, batches);
}
