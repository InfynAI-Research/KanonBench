#include "kernel_operator.h"
#include "bool_lines.h"
using namespace AscendC;

namespace {
constexpr uint32_t wordsPerLine = boolLineBytes / sizeof(int64_t);

// Zero maps to 01 and every other byte to 00. Each 7-bit sum is <=254,
// so carries never cross byte boundaries. The input need not be canonical.
__aicore__ inline int64_t invertBytes(uint64_t value) {
    constexpr uint64_t low = 0x7f7f7f7f7f7f7f7fULL;
    constexpr uint64_t high = 0x8080808080808080ULL;
    const uint64_t nonzero = ((value & low) + low) | value;
    return static_cast<int64_t>((~nonzero & high) >> 7);
}

__aicore__ inline void preloadFullLine(GM_ADDR address) {
    GlobalTensor<uint64_t> line;
    line.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(address), wordsPerLine);
    DataCachePreload(line, static_cast<int64_t>(0));
}

template <uint32_t Lines>
__aicore__ inline void invertAligned(GM_ADDR input, GM_ADDR output) {
    constexpr uint32_t words = Lines * wordsPerLine;
    GlobalTensor<int64_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(input), words);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(output), words);
    // Read pairs independently. Defer the first clean until all complete
    // cache lines have been populated by this single scalar producer.
    #pragma unroll
    for (uint32_t i = 0; i < words; i += 2) {
        const uint64_t a = static_cast<uint64_t>(src.GetValue(i));
        const uint64_t b = static_cast<uint64_t>(src.GetValue(i + 1));
        dst.SetValue(i, invertBytes(a));
        dst.SetValue(i + 1, invertBytes(b));
    }
    #pragma unroll
    for (uint32_t j = 0; j < Lines; ++j) {
        GlobalTensor<int64_t> line;
        line.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(output) + j * wordsPerLine,
                             wordsPerLine);
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(line);
    }
}

__aicore__ inline void invertLastLine(GM_ADDR input, GM_ADDR output, uint32_t bytes) {
    const uint32_t words = bytes / sizeof(int64_t);
    if (words) {
        GlobalTensor<int64_t> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(input), words);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(output), words);
        for (uint32_t i = 0; i < words; ++i) {
            dst.SetValue(i, invertBytes(static_cast<uint64_t>(src.GetValue(i))));
        }
    }
    // No speculative word load and no preload beyond the complete lines.
    GlobalTensor<uint8_t> srcBytes, dstBytes;
    srcBytes.SetGlobalBuffer(input, bytes);
    dstBytes.SetGlobalBuffer(output, bytes);
    for (uint32_t i = words * sizeof(int64_t); i < bytes; ++i) {
        dstBytes.SetValue(i, static_cast<uint8_t>(srcBytes.GetValue(i) == 0));
    }
    DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(dstBytes);
}
}

extern "C" __global__ __aicore__ void bool_core_lines(GM_ADDR input, GM_ADDR output, uint32_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // One scalar pipe owns all loads, stores and cache maintenance. There
    // are no MTE, vector or cross-core consumers to synchronize here.
    const uint32_t fullLines = bytes / boolLineBytes;
    if (fullLines) {
        preloadFullLine(output);
        if (fullLines > 1) {
            preloadFullLine(input + boolLineBytes);
            preloadFullLine(output + boolLineBytes);
        }
        if (fullLines > 1) invertAligned<2>(input, output);
        else invertAligned<1>(input, output);
    }
    const uint32_t rest = bytes % boolLineBytes;
    if (rest) {
        const uint32_t offset = bytes - rest;
        invertLastLine(input + offset, output + offset, rest);
    }
}
