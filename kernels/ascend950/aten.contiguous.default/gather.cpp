#include "kernel_operator.h"

using namespace AscendC;

template <HardEvent event>
__aicore__ inline void gatherSync() {
    SetFlag<event>(0);
    WaitFlag<event>(0);
}

__aicore__ inline int64_t sourceOffset(int64_t index, uint32_t rank,
                                      const int64_t* dims, __gm__ int64_t* metadata) {
    int64_t offset = 0;
    for (uint32_t axis = 0; axis < rank; ++axis) {
        const int64_t extent = rank <= 4 ? dims[2 * axis] : metadata[2 * axis];
        const int64_t stride = rank <= 4 ? dims[2 * axis + 1] : metadata[2 * axis + 1];
        offset += (index % extent) * stride;
        index /= extent;
    }
    return offset;
}

extern "C" __global__ __aicore__ void gather_bytes(
    GM_ADDR input, GM_ADDR output, GM_ADDR metadata, int64_t total, int64_t runBytes,
    int64_t tasks, uint32_t rank, int64_t size0, int64_t stride0, int64_t size1, int64_t stride1,
    int64_t size2, int64_t stride2, int64_t size3, int64_t stride3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t dims[8] = {size0, stride0, size1, stride1, size2, stride2, size3, stride3};
    auto remote = (__gm__ int64_t*)metadata;
    GlobalTensor<uint8_t> source, destination;
    source.SetGlobalBuffer((__gm__ uint8_t*)input);
    destination.SetGlobalBuffer((__gm__ uint8_t*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 49152);
    auto tile = buffer.Get<uint8_t>();
    const int64_t pieces = (runBytes - 1) / 49152 + 1;
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        int64_t start;
        uint32_t count;
        if (runBytes >= 32) {
            const int64_t row = task / pieces;
            const int64_t within = task % pieces * 49152;
            start = row * runBytes + within;
            count = runBytes - within < 49152 ? runBytes - within : 49152;
            const int64_t offset = sourceOffset(row, rank, dims, remote) + within;
            const DataCopyExtParams params{1, count, 0, 0, 0};
            const DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
            DataCopyPad(tile, source[offset], params, padding);
            gatherSync<HardEvent::MTE2_MTE3>();
        } else {
            start = task * 1024;
            count = total - start < 1024 ? total - start : 1024;
            uint32_t cursor = 0;
            while (cursor < count) {
                const int64_t position = start + cursor;
                const int64_t within = position % runBytes;
                const int64_t offset = sourceOffset(position / runBytes, rank, dims, remote) + within;
                const uint32_t length = runBytes - within < count - cursor ? runBytes - within : count - cursor;
                for (uint32_t byte = 0; byte < length; ++byte) {
                    tile.SetValue(cursor + byte, source.GetValue(offset + byte));
                }
                cursor += length;
            }
            gatherSync<HardEvent::S_MTE3>();
        }
        const DataCopyExtParams store{1, count, 0, 0, 0};
        DataCopyPad(destination[start], tile, store);
        if (task + GetBlockNum() < tasks) {
            if (runBytes >= 32) gatherSync<HardEvent::MTE3_MTE2>();
            else gatherSync<HardEvent::MTE3_S>();
        }
    }
}
