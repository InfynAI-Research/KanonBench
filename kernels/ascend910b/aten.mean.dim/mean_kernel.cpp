#include "kernel_operator.h"
using namespace AscendC;

template<bool Normalize, bool ScaleOnly>
__aicore__ inline void process_rows(GM_ADDR input, GM_ADDR output, uint32_t rows, uint32_t width, float reciprocal) {
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer((__gm__ float*)input);
    dst.SetGlobalBuffer((__gm__ float*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    constexpr uint32_t stagingCapacity = 128 * 1024 / sizeof(float);
    constexpr uint32_t scratchElements = 8 * 64;
    const uint32_t liveRows = rows < 8 ? rows : 8;
    const uint32_t capacityRows = stagingCapacity / width;
    const uint32_t tileRows = liveRows < capacityRows ? liveRows : capacityRows;
    const uint32_t dataElements = ScaleOnly ? 8 : tileRows * width;
    pipe.InitBuffer(buffer, (dataElements + scratchElements + 8) * sizeof(float));
    auto data = buffer.Get<float>();
    auto scratch = data[dataElements];
    auto sums = data[dataElements + scratchElements];
    uint32_t groups = (rows + 7) / 8;
    uint32_t first = groups * GetBlockIdx() / GetBlockNum();
    uint32_t end = groups * (GetBlockIdx() + 1) / GetBlockNum();
    for (uint32_t group = first; group < end; ++group) {
        uint32_t base = group * 8;
        uint32_t count = rows - base < 8 ? rows - base : 8;
        DataCopyExtParams part{1, count * 4, 0, 0, 0};
        if constexpr (ScaleOnly) {
            DataCopyPad(sums, src[base], part, DataCopyPadExtParams<float>{false,0,0,0});
            PipeBarrier<PIPE_ALL>();
        } else {
            const uint32_t partialsPerRow = width / 8;
            for (uint32_t offset = 0; offset < count; offset += tileRows) {
                const uint32_t remaining = count - offset;
                const uint32_t batch = remaining < tileRows ? remaining : tileRows;
                const uint32_t elements = batch * width;
                DataCopy(data, src[(base + offset) * width], elements);
                PipeBarrier<PIPE_ALL>();
                if (partialsPerRow <= 64) {
                    ReduceDataBlock<ReduceType::SUM>(scratch, data, 64, static_cast<uint8_t>(elements / 64), 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float>(sums[offset], scratch, static_cast<int32_t>(partialsPerRow), static_cast<uint8_t>(batch), 1, 1, static_cast<int32_t>(width / 64));
                    PipeBarrier<PIPE_V>();
                } else {
                    for (uint32_t row = 0; row < batch; ++row) {
                        ReduceSum<float>(sums[offset + row], data[row * width], scratch, static_cast<int32_t>(width));
                        PipeBarrier<PIPE_V>();
                    }
                }
                if (batch < remaining) PipeBarrier<PIPE_ALL>();
            }
            if constexpr (!Normalize) PipeBarrier<PIPE_ALL>();
        }
        if constexpr (Normalize) {
            Muls(sums, sums, reciprocal, count);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopyPad(dst[base], sums, part);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void mean_fused(GM_ADDR in, GM_ADDR out, uint32_t rows, uint32_t width, float inv) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    process_rows<true,false>(in,out,rows,width,inv);
}
extern "C" __global__ __aicore__ void mean_sums(GM_ADDR in, GM_ADDR out, uint32_t rows, uint32_t width, float inv) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    process_rows<false,false>(in,out,rows,width,inv);
}
extern "C" __global__ __aicore__ void mean_scale(GM_ADDR in, GM_ADDR out, uint32_t rows, uint32_t width, float inv) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    process_rows<true,true>(in,out,rows,width,inv);
}
extern "C" __global__ __aicore__ void mean_batched(GM_ADDR in, GM_ADDR out, uint32_t width, float inv) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    process_rows<true,false>(in,out,GetBlockNum() * 8u,width,inv);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_mean(void* stream, uint8_t* input, uint8_t* output, uint32_t rows, uint32_t width, uint32_t mode) {
    uint32_t groups = (rows + 7) / 8;
    uint32_t blocks = groups < 40 ? groups : 40;
    // A logical source negation commutes with the reduction. Fuse its
    // sign into the existing final scaling of all live outputs.
    const bool split = (mode & 1u) != 0;
    const float inv = ((mode & 2u) ? -1.0f : 1.0f) / width;
    if (split) {
        mean_sums<<<blocks,nullptr,stream>>>(input,output,rows,width,inv);
        mean_scale<<<blocks,nullptr,stream>>>(output,output,rows,width,inv);
    } else {
        mean_fused<<<blocks,nullptr,stream>>>(input,output,rows,width,inv);
    }
}
#endif
