#include "kernel_operator.h"
#include "tuning.h"

using namespace AscendC;

using DenseQueue = TQueBind<TPosition::VECIN, TPosition::VECOUT, 2>;

__aicore__ inline void processTile(DenseQueue& queue, GlobalTensor<float>& source,
                                   GlobalTensor<float>& destination, int64_t payloadBytes,
                                   int64_t slabBytes, int64_t slab, int64_t offset) {
        constexpr int64_t tileBytes = KANON_TUNE_TILE_BYTES;
        const int64_t remaining = slabBytes - offset;
        const uint32_t count = (remaining < tileBytes ? remaining : tileBytes) / 4;
        const int64_t available = payloadBytes - offset;
        const uint32_t valid = available <= 0 ? 0 :
            (available >= tileBytes ? tileBytes / 4 : available / 4);
        auto local = queue.AllocTensor<float>();
        if (valid != 0) {
            DataCopy(local, source[(slab * payloadBytes + offset) / 4], valid);
        }
        if (valid == count) {
            queue.EnQue(local);
            auto ready = queue.DeQue<float>();
            DataCopy(destination[(slab * slabBytes + offset) / 4], ready, count);
            queue.FreeTensor(ready);
        } else {
            queue.EnQue<TPosition::GM, TPosition::VECIN>(local);
            auto loaded = queue.DeQue<TPosition::GM, TPosition::VECIN, float>();
            const uint32_t zeros = count - valid;
            const uint32_t groups = zeros / 64;
            if (groups != 0) {
                Duplicate(loaded[valid], 0.0f, static_cast<int32_t>(groups * 64));
            }
            if (zeros % 64 != 0) {
                Duplicate(loaded[valid + groups * 64], 0.0f, static_cast<int32_t>(zeros % 64));
            }
            queue.EnQue<TPosition::VECOUT, TPosition::GM>(loaded);
            auto ready = queue.DeQue<TPosition::VECOUT, TPosition::GM, float>();
            DataCopy(destination[(slab * slabBytes + offset) / 4], ready, count);
            queue.FreeTensor(ready);
        }
}

extern "C" __global__ __aicore__ void pad_dense(
    GM_ADDR input, GM_ADDR output, int64_t slabs, int64_t payloadBytes, int64_t slabBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int64_t tileBytes = KANON_TUNE_TILE_BYTES;
    const int64_t tilesPerSlab = (slabBytes - 1) / tileBytes + 1;
    const int64_t total = slabs * tilesPerSlab;
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t wrapBytes = tilesPerSlab * tileBytes;
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    TPipe pipe;
    DenseQueue queue;
    pipe.InitBuffer(queue, 2, tileBytes);
    constexpr int64_t groupSize = 4;
    if (tilesPerSlab >= groupSize * cores) {
        const int64_t groupCount = (total - 1) / groupSize + 1;
        for (int64_t group = core; group < groupCount; group += cores) {
            const int64_t first = group * groupSize;
            int64_t slab = first / tilesPerSlab;
            int64_t offset = (first - slab * tilesPerSlab) * tileBytes;
            const int64_t length = total - first < groupSize ? total - first : groupSize;
            for (int64_t index = 0; index < length; ++index) {
                processTile(queue, source, destination, payloadBytes, slabBytes, slab, offset);
                offset += tileBytes;
                if (offset >= wrapBytes) {
                    offset -= wrapBytes;
                    ++slab;
                }
            }
        }
        return;
    }
    const int64_t base = total / cores;
    const int64_t extra = total % cores;
    const bool cyclic = tilesPerSlab >= cores;
    const int64_t begin = cyclic ? core : core * base + (core < extra ? core : extra);
    const int64_t end = cyclic ? total : begin + base + (core < extra);
    const int64_t step = cyclic ? cores : 1;
    const int64_t stepBytes = step * tileBytes;
    int64_t slab = begin / tilesPerSlab;
    int64_t offset = (begin - slab * tilesPerSlab) * tileBytes;
    for (int64_t tile = begin; tile < end; tile += step) {
        processTile(queue, source, destination, payloadBytes, slabBytes, slab, offset);
        offset += stepBytes;
        if (offset >= wrapBytes) {
            offset -= wrapBytes;
            ++slab;
        }
    }
}
