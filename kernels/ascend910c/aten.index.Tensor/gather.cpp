#include "kernel_operator.h"
#include "tuning.h"

using namespace AscendC;

template <typename Payload, typename Index, uint32_t TileBytes, bool Aligned>
class SliceGather {
    static constexpr uint32_t tileElements = TileBytes / sizeof(Payload);
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> queue;
    TBuf<TPosition::VECCALC> stages;
    TEventID ready[2];
    TEventID reusable[2];
    bool live[2] = {false, false};
    uint32_t nextStage = 0;
    GlobalTensor<Payload> source, output;
    GlobalTensor<Index> indices;
    int64_t pendingOffset = 0;
    uint32_t pendingCount = 0;

    __aicore__ inline void Drain() {
        auto slot = queue.DeQue<Payload>();
        uint32_t bytes = pendingCount * sizeof(Payload);
        if (Aligned || (bytes & 31) == 0) {
            DataCopy(output[pendingOffset], slot, pendingCount);
        } else {
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            DataCopyPad(output[pendingOffset], slot, params);
        }
        queue.FreeTensor(slot);
    }

    __aicore__ inline void Transfer(int64_t src, int64_t dst, uint32_t count) {
        if constexpr (Aligned) {
            const uint32_t stage = nextStage;
            auto buffer = stages.Get<Payload>()[stage * tileElements];
            if (live[stage]) WaitFlag<HardEvent::MTE3_MTE2>(reusable[stage]);
            DataCopy(buffer, source[src], count);
            SetFlag<HardEvent::MTE2_MTE3>(ready[stage]);
            WaitFlag<HardEvent::MTE2_MTE3>(ready[stage]);
            DataCopy(output[dst], buffer, count);
            SetFlag<HardEvent::MTE3_MTE2>(reusable[stage]);
            live[stage] = true;
            nextStage ^= 1;
            return;
        }
        auto slot = queue.AllocTensor<Payload>();
        uint32_t bytes = count * sizeof(Payload);
        if (Aligned || (bytes & 31) == 0) {
            DataCopy(slot, source[src], count);
        } else {
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<Payload> pad{false, 0, 0, 0};
            DataCopyPad(slot, source[src], params, pad);
        }
        queue.EnQue(slot);
        if (pendingCount != 0) Drain();
        pendingOffset = dst;
        pendingCount = count;
    }

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR src, GM_ADDR idx, GM_ADDR dst,
                               int64_t extent, int64_t rows, int64_t length) {
        if constexpr (Aligned) {
            pipe.InitBuffer(stages, 2 * TileBytes);
            for (uint32_t stage = 0; stage < 2; ++stage) {
                ready[stage] = pipe.AllocEventID<HardEvent::MTE2_MTE3>();
                reusable[stage] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
            }
        } else {
            pipe.InitBuffer(queue, 2, TileBytes);
        }
        source.SetGlobalBuffer(reinterpret_cast<__gm__ Payload*>(src));
        indices.SetGlobalBuffer(reinterpret_cast<__gm__ Index*>(idx));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ Payload*>(dst));
        const int64_t cores = GetBlockNum();
        const int64_t core = GetBlockIdx();
        constexpr int64_t unitElements = 4096;
        const bool partitionUnits = Aligned && length > 0 && length % unitElements == 0;
        const int64_t tilesPerSlice = partitionUnits ? length / unitElements : (length - 1) / tileElements + 1;
        const int64_t total = rows * tilesPerSlice;
        const int64_t base = total / cores;
        const int64_t extra = total % cores;
        const int64_t first = core * base + (core < extra ? core : extra);
        int64_t remaining = base + (core < extra);
        int64_t row = first / tilesPerSlice;
        if (partitionUnits) {
            int64_t write = first * unitElements;
            const int64_t end = (first + remaining) * unitElements;
            int64_t offset = write - row * length;
            while (write < end) {
                int64_t selected = indices.GetValue(row);
                if (selected < -extent || selected >= extent) break;
                if (selected < 0) selected += extent;
                int64_t read = selected * length + offset;
                const int64_t sliceEnd = write + (length - offset);
                const int64_t segmentEnd = sliceEnd < end ? sliceEnd : end;
                while (write < segmentEnd) {
                    const int64_t left = segmentEnd - write;
                    const uint32_t count = left < tileElements ? static_cast<uint32_t>(left) : tileElements;
                    Transfer(read, write, count);
                    read += count;
                    write += count;
                }
                ++row;
                offset = 0;
            }
        } else {
            int64_t tile = first - row * tilesPerSlice;
            while (remaining > 0) {
                int64_t selected = indices.GetValue(row);
                if (selected < -extent || selected >= extent) {
                    break;
                }
                if (selected < 0) selected += extent;
                const int64_t segment = remaining < tilesPerSlice - tile ? remaining : tilesPerSlice - tile;
                int64_t offset = tile * tileElements;
                int64_t read = selected * length + offset;
                int64_t write = row * length + offset;
                for (int64_t part = 0; part < segment; ++part) {
                    const int64_t left = length - offset;
                    const uint32_t count = left < tileElements ? static_cast<uint32_t>(left) : tileElements;
                    Transfer(read, write, count);
                    read += tileElements;
                    write += tileElements;
                    offset += tileElements;
                }
                remaining -= segment;
                ++row;
                tile = 0;
            }
        }
        if constexpr (Aligned) {
            for (uint32_t stage = 0; stage < 2; ++stage) {
                if (live[stage]) WaitFlag<HardEvent::MTE3_MTE2>(reusable[stage]);
            }
            for (uint32_t stage = 0; stage < 2; ++stage) {
                pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(ready[stage]);
                pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(reusable[stage]);
            }
        } else if (pendingCount != 0) {
            Drain();
        }
    }
};

extern "C" __global__ __aicore__ void gather_slices(GM_ADDR src, GM_ADDR idx, GM_ADDR dst,
    int64_t extent, int64_t rows, int64_t length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SliceGather<uint16_t, int64_t, KANON_TUNE_TILE_BYTES, true> gather;
    gather.Run(pipe, src, idx, dst, extent, rows, length);
}

extern "C" __global__ __aicore__ void gather_rows(GM_ADDR src, GM_ADDR idx, GM_ADDR dst,
    int64_t extent, int64_t rows, int64_t rowBytes, int64_t indexBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    if (indexBytes == 8) {
        SliceGather<uint8_t, int64_t, 32768, false> gather;
        gather.Run(pipe, src, idx, dst, extent, rows, rowBytes);
    } else {
        SliceGather<uint8_t, int32_t, 32768, false> gather;
        gather.Run(pipe, src, idx, dst, extent, rows, rowBytes);
    }
}
