#include "kernel_operator.h"

extern "C" __global__ __aicore__ void scatter_singleton(GM_ADDR output, GM_ADDR indices, uint32_t rows, float value) {
    *reinterpret_cast<__gm__ float *>(output) = value;
}
