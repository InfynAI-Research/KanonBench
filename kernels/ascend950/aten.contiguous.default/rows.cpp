#include "kernel_operator.h"

using namespace AscendC;

template <HardEvent event>
__aicore__ inline void synchronize() {
    SetFlag<event>(0);
    WaitFlag<event>(0);
}

extern "C" __global__ __aicore__ void broadcast_direct_store(
    GM_ADDR input, GM_ADDR output, uint32_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t lanes = 256 / sizeof(uint16_t);
    const uint32_t index = GetBlockIdx();
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer((__gm__ uint16_t*)input);
    destination.SetGlobalBuffer((__gm__ uint16_t*)output);
    // The host admits exactly one full vector per source row and
    // caps its repeated destination at one page. Read the row once.
    constexpr uint32_t page = 4096 / sizeof(uint16_t);
    LocalTensor<uint16_t> row(TPosition::VECIN, 0, lanes);
    LocalTensor<uint16_t> packed(TPosition::VECOUT, 256, page);
    DataCopy(row, source[index * lanes], lanes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto src = (__ubuf__ uint16_t*)row.GetPhyAddr();
    auto dst = (__ubuf__ uint16_t*)packed.GetPhyAddr();
    const uint16_t rows = repeats;
    const uint32_t size = repeats * lanes;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __VEC_SCOPE__ {
        auto full = Reg::CreateMask<uint16_t>();
        Reg::RegTensor<uint16_t> values;
        Reg::LoadAlign(values, src);
        for (uint16_t i = 0; i < rows; ++i) {
            Reg::StoreAlign(dst + i * lanes, values, full);
        }
    }
    synchronize<HardEvent::V_MTE3>();
    DataCopy(destination[index * size], packed, size);
}

extern "C" __global__ __aicore__ void broadcast_full_vector(
    GM_ADDR input, GM_ADDR output, uint32_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t lanes = 256 / sizeof(uint16_t);
    const uint32_t index = GetBlockIdx();
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer((__gm__ uint16_t*)input);
    destination.SetGlobalBuffer((__gm__ uint16_t*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 256 + 65536);
    auto row = storage.Get<uint16_t>();
    auto expanded = row[lanes];
    const CopyRepeatParams replicate(1, 1, lanes / 16, 0);
    DataCopy(row, source[index * lanes], lanes);
    synchronize<HardEvent::MTE2_V>();
    Copy(expanded, row, static_cast<uint64_t>(lanes), static_cast<uint8_t>(repeats), replicate);
    synchronize<HardEvent::V_MTE3>();
    DataCopy(destination[index * lanes * repeats], expanded, lanes * repeats);
}

extern "C" __global__ __aicore__ void broadcast_linear(
    GM_ADDR input, GM_ADDR output, uint32_t width, uint32_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t index = GetBlockIdx();
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer((__gm__ uint16_t*)input);
    destination.SetGlobalBuffer((__gm__ uint16_t*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 256 + 65536);
    auto row = storage.Get<uint16_t>();
    auto expanded = row[128];
    const CopyRepeatParams replicate(1, 1, width >> 4, 0);
    DataCopy(row, source[index * width], width);
    synchronize<HardEvent::MTE2_V>();
    Copy(expanded, row, static_cast<uint64_t>(width), static_cast<uint8_t>(repeats), replicate);
    synchronize<HardEvent::V_MTE3>();
    DataCopy(destination[index * width * repeats], expanded, width * repeats);
}

extern "C" __global__ __aicore__ void broadcast_rows(
    GM_ADDR input, GM_ADDR output, int64_t batches, int64_t groups,
    uint32_t repeats, uint32_t width, int64_t batchStride, int64_t groupStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer((__gm__ uint16_t*)input);
    destination.SetGlobalBuffer((__gm__ uint16_t*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 98304);
    auto row = storage.Get<uint16_t>();
    auto expanded = row[16384];
    const int64_t count = batches * groups;
    const uint32_t groupSize = width * repeats;
    const uint32_t chunks = width / 128;
    const uint32_t tail = width % 128;
    const CopyRepeatParams linear(1, 1, 8, 8);
    const CopyRepeatParams replicate(1, 1, width / 16, 0);
    for (int64_t index = GetBlockIdx(); index < count; index += GetBlockNum()) {
        const int64_t batch = batches == 1 ? 0 : index / groups;
        const int64_t offset = batch * batchStride + (index - batch * groups) * groupStride;
        DataCopy(row, source[offset], width);
        synchronize<HardEvent::MTE2_V>();
        if (width <= 128 && repeats <= 255) {
            Copy(expanded, row, static_cast<uint64_t>(width), static_cast<uint8_t>(repeats), replicate);
        } else {
            for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
                auto target = expanded[repeat * width];
                if (chunks) {
                    Copy(target, row, static_cast<uint64_t>(128), static_cast<uint8_t>(chunks), linear);
                }
                if (tail) {
                    Copy(target[chunks * 128], row[chunks * 128], static_cast<uint64_t>(tail), 1, linear);
                }
            }
        }
        synchronize<HardEvent::V_MTE3>();
        DataCopy(destination[index * groupSize], expanded, groupSize);
        if (index + GetBlockNum() < count) {
            synchronize<HardEvent::MTE3_MTE2>();
        }
    }
}

extern "C" __global__ __aicore__ void permuted_rows(
    GM_ADDR input, GM_ADDR output, int64_t tasks, int64_t sequence,
    int64_t heads, uint32_t width, uint32_t tileRows, uint32_t tileHeads) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer((__gm__ uint16_t*)input);
    destination.SetGlobalBuffer((__gm__ uint16_t*)output);
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> queue;
    pipe.InitBuffer(queue, 2, 49152);
    const int64_t headTiles = (heads + tileHeads - 1) / tileHeads;
    const int64_t sequenceTiles = (sequence + tileRows - 1) / tileRows;
    const uint16_t blocks = width / 16;
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const int64_t headStart = task % headTiles * tileHeads;
        const int64_t rowStart = task / headTiles % sequenceTiles * tileRows;
        const int64_t batch = task / headTiles / sequenceTiles;
        const uint16_t rows = sequence - rowStart < tileRows ? sequence - rowStart : tileRows;
        const uint16_t columns = heads - headStart < tileHeads ? heads - headStart : tileHeads;
        const int64_t base = batch * sequence * heads * width;
        const int64_t srcOffset = base + (headStart * sequence + rowStart) * width;
        const int64_t dstOffset = base + (rowStart * heads + headStart) * width;
        auto tile = queue.AllocTensor<uint16_t>();
        const DataCopyParams load(rows, blocks, 0, static_cast<uint16_t>((columns - 1) * blocks));
        for (uint32_t head = 0; head < columns; ++head) {
            DataCopy(tile[head * width], source[srcOffset + head * sequence * width], load);
        }
        queue.EnQue(tile);
        auto packed = queue.DeQue<uint16_t>();
        if (columns == heads) {
            DataCopy(destination[dstOffset], packed, static_cast<uint32_t>(rows) * columns * width);
        } else {
            const DataCopyParams store(rows, static_cast<uint16_t>(columns * blocks), 0,
                                       static_cast<uint16_t>((heads - columns) * blocks));
            DataCopy(destination[dstOffset], packed, store);
        }
        queue.FreeTensor(packed);
    }
}
