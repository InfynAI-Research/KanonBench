#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void copy_slabs(
    GM_ADDR source, GM_ADDR destination, int64_t slabBytes, int64_t srcPitch,
    int64_t dstPitch, int64_t chunks, int64_t tasks, uint32_t tileBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (chunks == 0) {
        // srcPitch and dstPitch describe the quotient and remainder in DMA blocks.
        const int64_t core = GetBlockIdx();
        const int64_t firstBlock = core * srcPitch + (core < dstPitch ? core : dstPitch);
        const int64_t ownedBlocks = srcPitch + (core < dstPitch ? 1 : 0);
        const int64_t offset = firstBlock * 32;
        const int64_t available = slabBytes - offset;
        const uint32_t count = static_cast<uint32_t>(available < ownedBlocks * 32 ? available : ownedBlocks * 32);
        TPipe densePipe;
        TBuf<TPosition::VECCALC> storage;
        densePipe.InitBuffer(storage, tileBytes);
        auto buffer = storage.Get<uint8_t>();
        GlobalTensor<uint8_t> denseInput, denseOutput;
        denseInput.SetGlobalBuffer(source);
        denseOutput.SetGlobalBuffer(destination);
        if ((count & 31) == 0) {
            DataCopy(buffer, denseInput[offset], count);
        } else {
            DataCopyPad(buffer, denseInput[offset], DataCopyExtParams(1, count, 0, 0, 0),
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        }
        const auto ready = static_cast<event_t>(densePipe.FetchEventID(HardEvent::MTE2_MTE3));
        SetFlag<HardEvent::MTE2_MTE3>(ready);
        WaitFlag<HardEvent::MTE2_MTE3>(ready);
        if ((count & 31) == 0) {
            DataCopy(denseOutput[offset], buffer, count);
        } else {
            DataCopyPad(denseOutput[offset], buffer, DataCopyExtParams(1, count, 0, 0, 0));
        }
        return;
    }
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> queue;
    pipe.InitBuffer(queue, 2, tileBytes);
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(source);
    output.SetGlobalBuffer(destination);
    const int64_t cores = GetBlockNum();
    const int64_t core = GetBlockIdx();
    const int64_t regular = tasks / cores, extra = tasks % cores;
    const int64_t begin = core * regular + (core < extra ? core : extra);
    const int64_t end = begin + regular + (core < extra);
    int64_t previous = 0;
    uint32_t previousBytes = 0;
    for (int64_t task = begin; task <= end; ++task) {
        int64_t target = 0;
        uint32_t count = 0;
        if (task < end) {
            const int64_t slab = task / chunks;
            const int64_t column = (task % chunks) * tileBytes;
            const int64_t remaining = slabBytes - column;
            count = static_cast<uint32_t>(remaining < tileBytes ? remaining : tileBytes);
            const int64_t offset = slab * srcPitch + column;
            target = slab * dstPitch + column;
            auto buffer = queue.AllocTensor<uint8_t>();
            if ((count & 31) == 0) {
                DataCopy(buffer, input[offset], count);
            } else {
                DataCopyPad(buffer, input[offset], DataCopyExtParams(1, count, 0, 0, 0),
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            }
            queue.EnQue(buffer);
        }
        if (task != begin) {
            auto buffer = queue.DeQue<uint8_t>();
            if ((previousBytes & 31) == 0) {
                DataCopy(output[previous], buffer, previousBytes);
            } else {
                DataCopyPad(output[previous], buffer, DataCopyExtParams(1, previousBytes, 0, 0, 0));
            }
            queue.FreeTensor(buffer);
        }
        previous = target;
        previousBytes = count;
    }
}

extern "C" __global__ __aicore__ void compact_rows(
    GM_ADDR source, GM_ADDR destination, int64_t rows, uint32_t width,
    uint32_t pitch, uint32_t tileRows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inputs;
    TQue<TPosition::VECOUT, 1> outputs;
    TBuf<TPosition::VECCALC> offsets;
    pipe.InitBuffer(inputs, 1, 32768);
    pipe.InitBuffer(outputs, 1, 16384);
    pipe.InitBuffer(offsets, 32768);
    GlobalTensor<uint16_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(destination));
    auto indices = offsets.Get<uint32_t>();
    const int64_t first = static_cast<int64_t>(GetBlockIdx()) * tileRows;
    const uint32_t maxRows = rows - first < tileRows ? static_cast<uint32_t>(rows - first) : tileRows;
    for (uint32_t row = 0; row < maxRows; ++row) {
        for (uint32_t lane = 0; lane < width; ++lane) {
            indices.SetValue(row * width + lane, (row * pitch + lane) * 2);
        }
    }
    const auto event = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
    for (int64_t row = first; row < rows; row += static_cast<int64_t>(GetBlockNum()) * tileRows) {
        const uint32_t count = rows - row < tileRows ? static_cast<uint32_t>(rows - row) : tileRows;
        const uint32_t span = (count - 1) * pitch + width;
        auto local = inputs.AllocTensor<uint16_t>();
        DataCopyPad(local, input[row * pitch], DataCopyExtParams(1, span * 2, 0, 0, 0),
                    DataCopyPadExtParams<uint16_t>{false, 0, 0, 0});
        inputs.EnQue(local);
        auto loaded = inputs.DeQue<uint16_t>();
        auto packed = outputs.AllocTensor<uint16_t>();
        Gather(packed, loaded, indices, 0u, count * width);
        outputs.EnQue(packed);
        inputs.FreeTensor(loaded);
        auto ready = outputs.DeQue<uint16_t>();
        DataCopyPad(output[row * width], ready, DataCopyExtParams(1, count * width * 2, 0, 0, 0));
        outputs.FreeTensor(ready);
    }
}
