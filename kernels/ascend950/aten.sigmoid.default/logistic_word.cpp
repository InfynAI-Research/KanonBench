#include "kernel_operator.h"
using namespace AscendC;

union WordBits { uint32_t bits; float value; };

__aicore__ inline uint16_t logisticWord(uint16_t raw) {
    const uint32_t magnitude = raw & 0x7fffu;
    const bool negative = raw & 0x8000u;
    if (magnitude > 0x7f80u) return static_cast<uint16_t>(raw | 0x0040u);
    WordBits x, scale, answer;
    x.bits = magnitude << 16;
    // exp(-96) is below half the least positive BF16 subnormal.
    if (x.value >= 96.0f) return negative ? 0u : 0x3f80u;

    // exp(-abs(x)) = 2^-k * exp(r), with |r| <= ln(2)/2 up to rounding.
    // Split ln(2) keeps k * ln(2)_hi exact. The degree-nine Taylor
    // remainder on this interval is less than 1.1e-11.
    const uint32_t k = static_cast<uint32_t>(x.value * 1.4426950408889634f + 0.5f);
    const float n = static_cast<float>(k);
    const float r = (n * 0.693145751953125f - x.value) + n * 1.4286068203094172e-6f;
    float p = 1.0f / 362880.0f;
    p = p * r + 1.0f / 40320.0f;
    p = p * r + 1.0f / 5040.0f;
    p = p * r + 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    if (k >= 126u) {
        // Here 1 + exp(-abs(x)) rounds to 1 in FP32. Count BF16
        // units of 2^-133 directly, keeping FP32 intermediates normal.
        if (!negative) return 0x3f80u;
        scale.bits = (127u + 133u - k) << 23;
        const float units = p * scale.value;
        const uint32_t whole = static_cast<uint32_t>(units);
        const float fraction = units - static_cast<float>(whole);
        return static_cast<uint16_t>(whole + (fraction > 0.5f ||
                                     (fraction == 0.5f && (whole & 1u))));
    }
    scale.bits = (127u - k) << 23;
    const float decay = p * scale.value;
    answer.value = (negative ? decay : 1.0f) / (1.0f + decay);
    return static_cast<uint16_t>((answer.bits + 0x7fffu + ((answer.bits >> 16) & 1u)) >> 16);
}

extern "C" __global__ __aicore__ void sigmoid_word(GM_ADDR input, GM_ADDR output, uint32_t flip) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GlobalTensor<uint64_t> line;
    line.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(output));
    DataCachePreload(line, static_cast<int64_t>(0));
    GlobalTensor<uint16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input), 1);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output), 1);
    const uint16_t bits = static_cast<uint16_t>(src.GetValue(0) ^ flip);
    dst.SetValue(0, logisticWord(bits));
    DataCacheCleanAndInvalid<uint16_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(dst);
}

