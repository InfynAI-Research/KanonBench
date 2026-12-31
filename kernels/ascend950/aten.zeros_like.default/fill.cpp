#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileBytes = 65536;

struct Span {
    uint64_t offset;
    uint64_t bytes;
};

__aicore__ inline Span partition(uint64_t bytes) {
    const uint64_t blocks = (bytes + 31) / 32;
    const uint32_t cores = GetBlockNum();
    const uint32_t core = GetBlockIdx();
    const uint64_t base = blocks / cores;
    const uint32_t extra = blocks % cores;
    const uint64_t offset = (core * base + (core < extra ? core : extra)) * 32;
    const uint64_t length = (base + (core < extra)) * 32;
    return {offset, length < bytes - offset ? length : bytes - offset};
}

__aicore__ inline void storeTile(__gm__ uint8_t* address, LocalTensor<float> zeros,
                                  uint32_t bytes) {
    GlobalTensor<uint8_t> output;
    output.SetGlobalBuffer(address, bytes);
    auto source = zeros.ReinterpretCast<uint8_t>();
    const uint32_t aligned = bytes & ~31U;
    if (aligned != 0) {
        DataCopy(output, source, aligned);
    }
    if (aligned != bytes) {
        DataCopyExtParams params{1, bytes - aligned, 0, 0, 0};
        DataCopyPad(output[aligned], source[aligned], params);
    }
}

__aicore__ inline void fillOnce(GM_ADDR output, uint64_t bytes) {
    const Span span = partition(bytes);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, tileBytes);
    auto zeros = buffer.Get<float>();
    const uint32_t vectors = (span.bytes + 255) / 256;
    Duplicate(zeros, 0.0f, static_cast<int32_t>(vectors * 64));
    const auto event = pipe.FetchEventID<HardEvent::V_MTE3>();
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    storeTile(output + span.offset, zeros, static_cast<uint32_t>(span.bytes));
}
}

extern "C" __global__ __aicore__ void zeros_fp32_aligned(GM_ADDR output, uint32_t span) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tileElements = tileBytes / sizeof(float);
    static_assert(tileElements * sizeof(float) % 256 == 0);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, tileElements * sizeof(float));
    const auto event = pipe.FetchEventID<HardEvent::V_MTE3>();
    auto zeros = buffer.Get<float>();
    const uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * span;
    const uint32_t elements = span / sizeof(float);
    GlobalTensor<float> destination;
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output + offset), elements);
    Duplicate(zeros, 0.0f, static_cast<int32_t>(elements));
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    DataCopy(destination, zeros, elements);
}

extern "C" __global__ __aicore__ void zeros_bytes(GM_ADDR output, uint64_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    fillOnce(output, bytes);
}

extern "C" __global__ __aicore__ void zeros_stream(GM_ADDR output, uint64_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const Span span = partition(bytes);
    TPipe pipe;
    TQue<TPosition::VECOUT, 2> queue;
    pipe.InitBuffer(queue, 2, tileBytes);
    const uint64_t tiles = (span.bytes + tileBytes - 1) / tileBytes;
    for (uint32_t slot = 0; slot < 2 && slot < tiles; ++slot) {
        auto zeros = queue.AllocTensor<float>();
        Duplicate(zeros, 0.0f, static_cast<int32_t>(tileBytes / sizeof(float)));
        queue.EnQue(zeros);
    }
    for (uint64_t tile = 0; tile < tiles; ++tile) {
        const uint64_t offset = tile * tileBytes;
        const uint64_t remaining = span.bytes - offset;
        const uint32_t length = remaining < tileBytes ? remaining : tileBytes;
        auto zeros = queue.DeQue<float>();
        storeTile(output + span.offset + offset, zeros, length);
        queue.FreeTensor(zeros);
        if (tile + 2 < tiles) {
            auto recycled = queue.AllocTensor<float>();
            queue.EnQue(recycled);
        }
    }
}
