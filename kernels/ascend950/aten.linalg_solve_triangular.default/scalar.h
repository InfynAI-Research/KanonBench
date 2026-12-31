#pragma once
#include <stdint.h>

constexpr int lanes = 128;
struct System {
    int64_t order, columns, rowA, colA, rowB, colB, flags;
    int64_t baseA, baseB, baseX;
    int width;

    SOLVE_DEVICE inline int64_t index(int64_t position) const {
        return flags & 1 ? order - 1 - position : position;
    }

    SOLVE_DEVICE inline void locate(int64_t job, int64_t panels, SOLVE_GLOBAL int64_t *meta, int64_t rank) {
        int64_t batch = job / panels, start = job % panels * lanes;
        width = columns - start < lanes ? columns - start : lanes;
        baseX = batch * order * columns + start;
        baseA = 0;
        baseB = start * colB;
        for (int64_t axis = 0; axis < rank; ++axis) {
            int64_t extent = meta[3 * axis];
            baseA += (batch % extent) * meta[3 * axis + 1];
            baseB += (batch % extent) * meta[3 * axis + 2];
            batch /= extent;
        }
    }
};
template<class Real>
struct Number { Real real, imag; };

template<class Dest, class Source>
SOLVE_DEVICE inline Dest convertScalar(Source value) {
    return Dest(value);
}

template<class Storage, class Real, bool complexValue>
SOLVE_DEVICE inline Number<Real> readNumber(SOLVE_GLOBAL Storage *ptr, int64_t index, bool conj, bool neg) {
    constexpr int parts = complexValue ? 2 : 1;
    Real real = convertScalar<Real>(ptr[parts * index]);
    Real imag = 0;
    if constexpr (complexValue) imag = Real(ptr[parts * index + 1]);
    return {neg ? -real : real, conj != neg ? -imag : imag};
}

template<class Storage, class Real, bool complexValue = false>
SOLVE_DEVICE inline void scalarSolve(const System &sys, GM_ADDR coeff, GM_ADDR rhs, GM_ADDR dest) {
    auto matrix = (SOLVE_GLOBAL Storage*)coeff;
    auto input = (SOLVE_GLOBAL Storage*)rhs;
    auto output = (SOLVE_GLOBAL Storage*)dest;
    for (int64_t pos = 0; pos < sys.order; ++pos) {
        int64_t row = sys.index(pos);
        int64_t addrA = sys.baseA + row * sys.rowA;
        for (int lane = 0; lane < sys.width; ++lane) {
            auto value = readNumber<Storage,Real,complexValue>(input, sys.baseB + row * sys.rowB + lane * sys.colB,
                                                              sys.flags & 8, sys.flags & 32);
            for (int64_t prev = 0; prev < pos; ++prev) {
                int64_t col = sys.index(prev);
                auto scale = readNumber<Storage,Real,complexValue>(matrix, addrA + col * sys.colA, sys.flags & 4, sys.flags & 16);
                auto solved = readNumber<Storage,Real,complexValue>(output, sys.baseX + col * sys.columns + lane, false, false);
                value.real -= scale.real * solved.real - scale.imag * solved.imag;
                if constexpr (complexValue) value.imag -= scale.real * solved.imag + scale.imag * solved.real;
            }
            if (!(sys.flags & 2)) {
                auto diag = readNumber<Storage,Real,complexValue>(matrix, addrA + row * sys.colA, sys.flags & 4, sys.flags & 16);
                if constexpr (complexValue) {
                    bool swap = (diag.real < 0 ? -diag.real : diag.real) < (diag.imag < 0 ? -diag.imag : diag.imag);
                    Real ratio = swap ? diag.real / diag.imag : diag.imag / diag.real;
                    Real denom = swap ? diag.imag + diag.real * ratio : diag.real + diag.imag * ratio;
                    Real real = swap ? value.real * ratio + value.imag : value.real + value.imag * ratio;
                    Real imag = swap ? value.imag * ratio - value.real : value.imag - value.real * ratio;
                    value = {real / denom, imag / denom};
                } else value.real /= diag.real;
            }
            int64_t offset = (sys.baseX + row * sys.columns + lane) * (complexValue ? 2 : 1);
            output[offset] = convertScalar<Storage>(value.real);
            if constexpr (complexValue) output[offset + 1] = Storage(value.imag);
        }
    }
}
