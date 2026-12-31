#include "kernel_operator.h"
#include "neg_meta.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileLanes = 8192;
constexpr uint32_t tileBytes = tileLanes * sizeof(uint16_t);

__aicore__ inline uint64_t boundary(uint64_t total, uint32_t block) {
    const uint32_t blocks = GetBlockNum();
    const uint64_t extra = total % blocks;
    return total / blocks * block + (block < extra ? block : extra);
}

class SignPipe {
public:
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<QuePosition::VECCALC> maskBuffer;
    TBuf<QuePosition::VECCALC> scratchBuffer;

    __aicore__ inline void Init(TPipe& pipe, uint32_t lanes, bool fp32) {
        pipe.InitBuffer(inputs, 2, tileBytes);
        pipe.InitBuffer(outputs, 2, tileBytes);
        pipe.InitBuffer(maskBuffer, tileBytes);
        pipe.InitBuffer(scratchBuffer, tileBytes);
        if (fp32) {
            Duplicate(maskBuffer.Get<int32_t>(), static_cast<int32_t>(0x80000000u), lanes / 2);
        } else {
            Duplicate(maskBuffer.Get<uint16_t>(), static_cast<uint16_t>(0x8000), lanes);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Flip(uint32_t lanes) {
        auto source = inputs.DeQue<uint16_t>();
        auto result = outputs.AllocTensor<uint16_t>();
        auto mask = maskBuffer.Get<uint16_t>();
        auto scratch = scratchBuffer.Get<uint16_t>();
        Or(result, source, mask, lanes);
        And(scratch, source, mask, lanes);
        PipeBarrier<PIPE_V>();
        Not(scratch, scratch, lanes);
        PipeBarrier<PIPE_V>();
        And(result, result, scratch, lanes);
        PipeBarrier<PIPE_V>();
        inputs.FreeTensor(source);
        outputs.EnQue(result);
    }

    __aicore__ inline void Load(GlobalTensor<uint16_t> source, uint32_t lanes) {
        auto local = inputs.AllocTensor<uint16_t>();
        if ((lanes & 15) == 0) {
            DataCopy(local, source, lanes);
        } else {
            DataCopyExtParams params(1, lanes * 2, 0, 0, 0);
            DataCopyPadExtParams<uint16_t> padding(false, 0, 0, 0);
            DataCopyPad(local, source, params, padding);
        }
        inputs.EnQue(local);
    }

    __aicore__ inline void Store(GlobalTensor<uint16_t> destination, uint32_t lanes) {
        auto local = outputs.DeQue<uint16_t>();
        if ((lanes & 15) == 0) {
            DataCopy(destination, local, lanes);
        } else {
            DataCopyExtParams params(1, lanes * 2, 0, 0, 0);
            DataCopyPad(destination, local, params);
        }
        outputs.FreeTensor(local);
    }
};

__aicore__ inline uint64_t sourceIndex(const NegMeta& meta, uint64_t index) {
    uint64_t offset = index % meta.run;
    uint64_t outer = index / meta.run;
    for (uint32_t axis = 0; axis < meta.rank; ++axis) {
        offset += (outer % meta.sizes[axis]) * meta.strides[axis];
        outer /= meta.sizes[axis];
    }
    return offset;
}

__aicore__ inline void processRuns(GM_ADDR input, GM_ADDR output, const NegMeta& meta, TPipe& pipe) {
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    const uint32_t lanesPerElement = meta.elementBytes / 2;
    const uint32_t capacity = tileLanes / lanesPerElement;
    const uint64_t begin = boundary(meta.count, GetBlockIdx());
    const uint64_t end = boundary(meta.count, GetBlockIdx() + 1);
    SignPipe buffers;
    buffers.Init(pipe, tileLanes, lanesPerElement == 2);
    for (uint64_t index = begin; index < end;) {
        const uint64_t remaining = meta.run - index % meta.run;
        const uint64_t available = remaining < end - index ? remaining : end - index;
        const uint32_t count = available < capacity ? static_cast<uint32_t>(available) : capacity;
        const uint32_t lanes = count * lanesPerElement;
        const uint64_t offset = sourceIndex(meta, index);
        buffers.Load(source[offset * lanesPerElement], lanes);
        buffers.Flip(lanes);
        buffers.Store(destination[index * lanesPerElement], lanes);
        index += count;
    }
}

__aicore__ inline void processBytes(GM_ADDR input, GM_ADDR output, const NegMeta& meta, TPipe& pipe) {
    GlobalTensor<uint8_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    pipe.InitBuffer(inputs, 1, tileBytes);
    pipe.InitBuffer(outputs, 1, tileBytes);
    const uint32_t bytes = meta.elementBytes;
    const uint32_t capacity = tileBytes / bytes;
    const uint64_t begin = boundary(meta.count, GetBlockIdx());
    const uint64_t end = boundary(meta.count, GetBlockIdx() + 1);
    for (uint64_t index = begin; index < end;) {
        const uint64_t remaining = meta.run - index % meta.run;
        const uint64_t available = remaining < end - index ? remaining : end - index;
        const uint32_t count = available < capacity ? static_cast<uint32_t>(available) : capacity;
        const uint32_t length = count * bytes;
        const uint64_t offset = sourceIndex(meta, index);
        DataCopyExtParams params(1, length, 0, 0, 0);
        DataCopyPadExtParams<uint8_t> padding(false, 0, 0, 0);
        auto loaded = inputs.AllocTensor<uint8_t>();
        DataCopyPad(loaded, source[offset * bytes], params, padding);
        inputs.EnQue(loaded);
        auto local = inputs.DeQue<uint8_t>();
        auto result = outputs.AllocTensor<uint8_t>();
        PipeBarrier<PIPE_ALL>();
        for (uint32_t base = 0; base < length; base += bytes) {
            uint32_t carry = 1;
            for (uint32_t pos = 0; pos < bytes; ++pos) {
                uint32_t value = local.GetValue(base + pos);
                if (meta.componentBytes) {
                    if ((pos + 1 == meta.componentBytes && meta.flipReal) ||
                        (pos + 1 == bytes && bytes != meta.componentBytes && meta.flipImag)) {
                        value ^= 128;
                    }
                } else if (meta.flipReal) {
                    value = (255u - value) + carry;
                    carry = value >> 8;
                }
                result.SetValue(base + pos, static_cast<uint8_t>(value));
            }
        }
        PipeBarrier<PIPE_ALL>();
        inputs.FreeTensor(local);
        outputs.EnQue(result);
        auto stored = outputs.DeQue<uint8_t>();
        DataCopyPad(destination[index * bytes], stored, params);
        outputs.FreeTensor(stored);
        index += count;
    }
}
}

extern "C" __global__ __aicore__ void neg_rows_uniform(GM_ADDR input, GM_ADDR output,
                                                       uint32_t count, uint32_t rowBlocks,
                                                       uint32_t gapBlocks, uint32_t lanes,
                                                       uint64_t sourceStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t block = GetBlockIdx();
    TPipe pipe;
    TBuf<QuePosition::VECCALC> inputBuffer;
    TBuf<QuePosition::VECCALC> outputBuffer;
    TBuf<QuePosition::VECCALC> maskBuffer;
    TBuf<QuePosition::VECCALC> scratchBuffer;
    pipe.InitBuffer(inputBuffer, tileBytes);
    pipe.InitBuffer(outputBuffer, tileBytes);
    pipe.InitBuffer(maskBuffer, tileBytes);
    pipe.InitBuffer(scratchBuffer, tileBytes);
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input) + block * sourceStride);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output) + block * lanes);
    auto local = inputBuffer.Get<uint16_t>();
    auto result = outputBuffer.Get<uint16_t>();
    const auto loadEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    const auto storeEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    DataCopyParams params(static_cast<uint16_t>(count), static_cast<uint16_t>(rowBlocks),
                          static_cast<uint16_t>(gapBlocks), 0);
    DataCopy(local, source, params);
    SetFlag<HardEvent::MTE2_V>(loadEvent);
    auto mask = maskBuffer.Get<uint16_t>();
    auto scratch = scratchBuffer.Get<uint16_t>();
    Duplicate(mask, static_cast<uint16_t>(0x8000), lanes);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(loadEvent);
    Or(result, local, mask, lanes);
    And(scratch, local, mask, lanes);
    PipeBarrier<PIPE_V>();
    Not(scratch, scratch, lanes);
    PipeBarrier<PIPE_V>();
    And(result, result, scratch, lanes);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(storeEvent);
    WaitFlag<HardEvent::V_MTE3>(storeEvent);
    DataCopy(destination, result, lanes);
}

extern "C" __global__ __aicore__ void neg_rows_small(GM_ADDR input, GM_ADDR output,
                                                     uint32_t quotient, uint32_t remainder,
                                                     uint32_t width, uint32_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    const uint64_t begin = static_cast<uint64_t>(block) * quotient +
                           (block < remainder ? block : remainder);
    const uint32_t count = quotient + (block < remainder);
    const uint32_t lanes = count * width;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<QuePosition::VECCALC> maskBuffer;
    TBuf<QuePosition::VECCALC> scratchBuffer;
    pipe.InitBuffer(inputs, 1, tileBytes);
    pipe.InitBuffer(outputs, 1, tileBytes);
    pipe.InitBuffer(maskBuffer, tileBytes);
    pipe.InitBuffer(scratchBuffer, tileBytes);
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input) + begin * pitch);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output) + begin * width);
    auto loaded = inputs.AllocTensor<uint16_t>();
    DataCopyParams params(static_cast<uint16_t>(count), static_cast<uint16_t>(width >> 4),
                          static_cast<uint16_t>((pitch - width) >> 4), 0);
    DataCopy(loaded, source, params);
    inputs.EnQue(loaded);
    auto mask = maskBuffer.Get<uint16_t>();
    auto scratch = scratchBuffer.Get<uint16_t>();
    Duplicate(mask, static_cast<uint16_t>(0x8000), lanes);
    PipeBarrier<PIPE_V>();
    auto local = inputs.DeQue<uint16_t>();
    auto result = outputs.AllocTensor<uint16_t>();
    Or(result, local, mask, lanes);
    And(scratch, local, mask, lanes);
    PipeBarrier<PIPE_V>();
    Not(scratch, scratch, lanes);
    PipeBarrier<PIPE_V>();
    And(result, result, scratch, lanes);
    PipeBarrier<PIPE_V>();
    inputs.FreeTensor(local);
    outputs.EnQue(result);
    auto stored = outputs.DeQue<uint16_t>();
    DataCopy(destination, stored, lanes);
    outputs.FreeTensor(stored);
}

extern "C" __global__ __aicore__ void neg_rows(GM_ADDR input, GM_ADDR output, uint64_t rows,
                                               uint32_t width, uint32_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SignPipe buffers;
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    const uint64_t begin = boundary(rows, GetBlockIdx());
    const uint64_t end = boundary(rows, GetBlockIdx() + 1);
    const uint32_t fit = tileLanes / width;
    const uint32_t tileRows = fit < 4095 ? fit : 4095;
    const uint32_t maxRows = end - begin < tileRows ? static_cast<uint32_t>(end - begin) : tileRows;
    buffers.Init(pipe, maxRows * width, false);
    for (uint64_t row = begin; row < end;) {
        const uint32_t count = end - row < tileRows ? static_cast<uint32_t>(end - row) : tileRows;
        auto local = buffers.inputs.AllocTensor<uint16_t>();
        DataCopyParams params(static_cast<uint16_t>(count), static_cast<uint16_t>(width / 16),
                              static_cast<uint16_t>((pitch - width) / 16), 0);
        DataCopy(local, source[row * pitch], params);
        buffers.inputs.EnQue(local);
        buffers.Flip(count * width);
        buffers.Store(destination[row * width], count * width);
        row += count;
    }
}

extern "C" __global__ __aicore__ void neg_flat(GM_ADDR input, GM_ADDR output, uint64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SignPipe buffers;
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    const uint64_t tiles = (count + 4095) / 4096;
    const uint64_t begin = boundary(tiles, GetBlockIdx()) * tileLanes;
    const uint64_t limit = boundary(tiles, GetBlockIdx() + 1) * tileLanes;
    const uint64_t end = limit < count * 2 ? limit : count * 2;
    buffers.Init(pipe, end - begin < tileLanes ? static_cast<uint32_t>(end - begin) : tileLanes, true);
    for (uint64_t offset = begin; offset < end; offset += tileLanes) {
        const uint32_t lanes = end - offset < tileLanes ? static_cast<uint32_t>(end - offset) : tileLanes;
        buffers.Load(source[offset], lanes);
        buffers.Flip(lanes);
        buffers.Store(destination[offset], lanes);
    }
}

extern "C" __global__ __aicore__ void neg_general(GM_ADDR input, GM_ADDR output, NegMeta meta) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    if (meta.flipReal && meta.componentBytes == meta.elementBytes &&
        (meta.elementBytes == 2 || meta.elementBytes == 4)) {
        processRuns(input, output, meta, pipe);
    } else {
        processBytes(input, output, meta, pipe);
    }
}
