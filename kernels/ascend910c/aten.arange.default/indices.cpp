#include "kernel_operator.h"

constexpr uint32_t tileSize = 512;

extern "C" __global__ __aicore__ void index_single(GM_ADDR output) {
    *reinterpret_cast<__gm__ int64_t*>(output) = 0;
}

extern "C" __global__ __aicore__ void index_tiles(GM_ADDR output, uint32_t length) {
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratch;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> queue;
    pipe.InitBuffer(scratch, tileSize * sizeof(float));
    pipe.InitBuffer(queue, 1, tileSize * sizeof(int64_t));
    auto indices = scratch.Get<float>();
    AscendC::GlobalTensor<int64_t> result;
    result.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(output), length);
    for (uint32_t offset = AscendC::GetBlockIdx() * tileSize; offset < length; offset += AscendC::GetBlockNum() * tileSize) {
        uint32_t count = length - offset < tileSize ? length - offset : tileSize;
        auto values = queue.AllocTensor<int64_t>();
        int32_t first = static_cast<int32_t>(offset);
        AscendC::CreateVecIndex(indices, static_cast<float>(first), count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(values, indices, AscendC::RoundMode::CAST_RINT, count);
        queue.EnQue(values);
        values = queue.DeQue<int64_t>();
        AscendC::DataCopyExtParams copy{1, count * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        AscendC::DataCopyPad(result[offset], values, copy);
        queue.FreeTensor(values);
    }
}

extern "C" void launch_indices(void* stream, uint8_t* output, uint32_t length, bool specialize) {
    if (length == 1 && specialize) {
        index_single<<<1, nullptr, stream>>>(output);
    } else {
        uint32_t tiles = (length + tileSize - 1) / tileSize;
        uint32_t blocks = tiles < 48 ? tiles : 48;
        index_tiles<<<blocks, nullptr, stream>>>(output, length);
    }
}
