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

extern "C" __global__ __aicore__ void zeros_fp32(GM_ADDR output, uint64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (count == 1) {
        *reinterpret_cast<__gm__ float*>(output) = 0.0f;
        return;
    }
    fillOnce(output, count * sizeof(float));
}

