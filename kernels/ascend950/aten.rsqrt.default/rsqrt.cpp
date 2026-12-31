#include "kernel_operator.h"
using namespace AscendC;
constexpr uint32_t tile = 2048;

// All global-memory accesses here are DMA transfers, including partial
// lines. A block reads and writes only the valid bytes of its own tile.
__aicore__ inline void inverseTile(GM_ADDR input, GM_ADDR output, uint32_t size) {
    constexpr uint32_t bytes = tile * sizeof(float);
    LocalTensor<float> operand(TPosition::VECCALC, 0, tile);
    LocalTensor<float> result(TPosition::VECCALC, bytes, tile);
    const uint32_t valid = size * sizeof(float);
#if defined(__DAV_VEC__)
    auto src = (__ubuf__ float*)operand.GetPhyAddr();
    auto dst = (__ubuf__ float*)result.GetPhyAddr();
    copy_gm_to_ubuf_align_v2(src, (__gm__ float*)input, 0, 1, valid, 0, 0, false, 0, 0, 0);
#else
    GlobalTensor<float> from;
    from.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), size);
    const DataCopyExtParams part{1, valid, 0, 0, 0};
    DataCopyPad(operand, from, part, DataCopyPadExtParams<float>{});
#endif
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Rsqrt(result, operand, size);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
#if defined(__DAV_VEC__)
    copy_ubuf_to_gm_align_v2(output, (__ubuf__ void*)dst, 0, 1, valid, 0, 0, 0);
#else
    GlobalTensor<float> to;
    to.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), size);
    DataCopyPad(to, result, part);
#endif
}

extern "C" __global__ __aicore__ void rsqrt_tiny(GM_ADDR input, GM_ADDR output, uint32_t size) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    inverseTile(input, output, size);
}

extern "C" __global__ __aicore__ void rsqrt_tiles(GM_ADDR input, GM_ADDR output, uint32_t size) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t stride = static_cast<uint64_t>(GetBlockNum()) * tile;
    for (uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * tile; offset < size; offset += stride) {
        const uint32_t length = size - offset < tile ? size - offset : tile;
        inverseTile(input + offset * sizeof(float), output + offset * sizeof(float), length);
        if (offset + stride < size) PipeBarrier<PIPE_ALL>();
    }
}
