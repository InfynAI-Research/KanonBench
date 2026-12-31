#include "kernel_operator.h"
#include "simt_api/cpp/kernel_simt_intf.h"

using namespace AscendC;

namespace {
__simt_callee__ inline void Decode(__gm__ const int64_t* metadata, int64_t index,
                                   int64_t begin, int64_t end, int64_t& left, int64_t& right) {
    for (int64_t axis = end; axis > begin; --axis) {
        const int64_t offset = (axis - 1) * 3;
        const int64_t size = metadata[offset];
        const int64_t coordinate = index % size;
        index /= size;
        left += coordinate * metadata[offset + 1];
        right += coordinate * metadata[offset + 2];
    }
}

template<typename Element, typename Accumulator, bool complexValue = false, bool integral = false>
__simt_vf__ __launch_bounds__(256) inline void Contract(
    __gm__ Element* left, __gm__ Element* right, __gm__ Element* result,
    __gm__ int64_t* metadata, int64_t count, int64_t reduction, int64_t rank, int64_t axes,
    int64_t flags, int64_t block, int64_t blocks) {
    const bool binary = flags & 1;
    const int64_t step = Simt::GetThreadNum() * blocks;
    const int64_t first = block * Simt::GetThreadNum() + Simt::GetThreadIdx();
    const int64_t leftStep = axes > rank ? metadata[3 * rank + 1] : 0;
    const int64_t rightStep = axes > rank ? metadata[3 * rank + 2] : 0;
    for (int64_t index = first; index < count; index += step) {
        int64_t leftBase = 0, rightBase = 0;
        Decode(metadata, index, 0, rank, leftBase, rightBase);
        Accumulator real = 0, imaginary = 0;
        for (int64_t term = 0; term < reduction; ++term) {
            int64_t leftOffset = leftBase, rightOffset = rightBase;
            if (axes <= rank + 1) {
                leftOffset += term * leftStep;
                rightOffset += term * rightStep;
            } else {
                Decode(metadata, term, rank, axes, leftOffset, rightOffset);
            }
            if constexpr (complexValue) {
                Accumulator leftReal = left[leftOffset * 2];
                Accumulator leftImag = left[leftOffset * 2 + 1];
                Accumulator rightReal = binary ? right[rightOffset * 2] : 1;
                Accumulator rightImag = binary ? right[rightOffset * 2 + 1] : 0;
                if (flags & 8) leftImag = -leftImag;
                if (flags & 16) rightImag = -rightImag;
                if (flags & 2) { leftReal = -leftReal; leftImag = -leftImag; }
                if (flags & 4) { rightReal = -rightReal; rightImag = -rightImag; }
                if (binary) {
                    real += leftReal * rightReal - leftImag * rightImag;
                    imaginary += leftReal * rightImag + leftImag * rightReal;
                } else {
                    real += leftReal;
                    imaginary += leftImag;
                }
            } else {
                Accumulator lhs = static_cast<Accumulator>(left[leftOffset]);
                Accumulator rhs = binary ? static_cast<Accumulator>(right[rightOffset]) : Accumulator(1);
                if (flags & 2) lhs = -lhs;
                if (flags & 4) rhs = -rhs;
                real += lhs * rhs;
            }
        }
        if constexpr (complexValue) {
            result[index * 2] = real;
            result[index * 2 + 1] = imaginary;
        } else if constexpr (integral) {
            if (binary) result[index] = static_cast<Element>(real);
            else reinterpret_cast<__gm__ int64_t*>(result)[index] = static_cast<int64_t>(real);
        } else {
            result[index] = static_cast<Element>(real);
        }
    }
}

template<typename Element, typename Accumulator, bool complexValue = false, bool integral = false>
__aicore__ inline void Launch(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR result, GM_ADDR metadata,
                              int64_t count, int64_t reduction, int64_t rank, int64_t axes, int64_t flags) {
    Simt::VF_CALL<Contract<Element, Accumulator, complexValue, integral>>(Simt::Dim3(256),
        reinterpret_cast<__gm__ Element*>(lhs), reinterpret_cast<__gm__ Element*>(rhs),
        reinterpret_cast<__gm__ Element*>(result), reinterpret_cast<__gm__ int64_t*>(metadata),
        count, reduction, rank, axes, flags, static_cast<int64_t>(GetBlockIdx()), static_cast<int64_t>(GetBlockNum()));
}
}

extern "C" __global__ __aicore__ void einsum_strided(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR result, GM_ADDR metadata, int64_t count, int64_t reduction,
    int64_t rank, int64_t axes, int64_t kind, int64_t flags) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#define DISPATCH_CASE(code, ...) case code: Launch<__VA_ARGS__>(lhs, rhs, result, metadata, count, reduction, rank, axes, flags); break
    switch (kind) {
        DISPATCH_CASE(0, float, float);
        DISPATCH_CASE(1, half, float);
        DISPATCH_CASE(2, bfloat16_t, float);
        DISPATCH_CASE(4, int64_t, uint64_t, false, true);
        DISPATCH_CASE(5, int32_t, uint64_t, false, true);
        DISPATCH_CASE(6, int16_t, uint64_t, false, true);
        DISPATCH_CASE(7, int8_t, uint64_t, false, true);
        DISPATCH_CASE(8, uint8_t, uint64_t, false, true);
        DISPATCH_CASE(9, bool, uint64_t, false, true);
        DISPATCH_CASE(10, float, float, true);
    }
#undef DISPATCH_CASE
}
