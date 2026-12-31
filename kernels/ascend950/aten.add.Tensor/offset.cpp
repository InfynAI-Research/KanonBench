#include "kernel_operator.h"
using namespace AscendC;

// Single FP32 input and scalar right operand. Use the AIC scalar pipe
// with normal cache maintenance, no vector setup or UB transfer.
extern "C" __global__ __aicore__ void add_single_word(GM_ADDR input, GM_ADDR output,
                                                      float value, float alpha) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GlobalTensor<uint64_t> line;
    line.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(output));
    DataCachePreload(line, static_cast<int64_t>(0));
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), 1);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), 1);
    const float offset = value * alpha;
    const float current = src.GetValue(0);
    dst.SetValue(0, current + offset);
    DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(dst);
}
