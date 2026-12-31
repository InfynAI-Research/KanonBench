#include "kernel_operator.h"
using namespace AscendC;

class DensePad {
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> queue;
    TBuf<TPosition::VECCALC> zeros;
    GlobalTensor<float> src;
    GlobalTensor<float> dst;

    __aicore__ inline void Drain(int64_t offset, uint32_t count) {
        auto data = queue.DeQue<float>();
        DataCopy(dst[offset], data, count);
        queue.FreeTensor(data);
    }

    __aicore__ inline void Packed(int64_t slabs, int64_t payloadBytes,
                                  int64_t suffixBytes, uint32_t tileBytes) {
        const int64_t cores = GetBlockNum();
        const int64_t core = GetBlockIdx();
        const int64_t share = slabs / cores;
        const int64_t extra = slabs % cores;
        const int64_t first = core * share + (core < extra ? core : extra);
        const int64_t owned = share + (core < extra);
        const int64_t pitchBytes = payloadBytes + suffixBytes;
        const int64_t capacity = tileBytes / pitchBytes;
        const int64_t batch = owned < capacity ? owned : capacity;
        const int64_t groups = (owned - 1) / batch + 1;
        const uint32_t slot = static_cast<uint32_t>(batch * pitchBytes / 4);
        const uint32_t slots = groups > 1 ? 2 : 1;
        pipe.InitBuffer(zeros, slots * slot * sizeof(float));
        auto packed = zeros.Get<float>();
        Duplicate(packed, 0.0f, static_cast<int32_t>(slots * slot));
        auto initialized = pipe.FetchEventID(HardEvent::V_MTE2);
        SetFlag<HardEvent::V_MTE2>(initialized);
        WaitFlag<HardEvent::V_MTE2>(initialized);
        auto loaded = pipe.FetchEventID(HardEvent::MTE2_MTE3);
        auto stored = pipe.FetchEventID(HardEvent::MTE3_MTE2);
        DataCopyParams load{};
        load.blockLen = static_cast<uint16_t>(payloadBytes / 32);
        load.srcStride = 0;
        load.dstStride = static_cast<uint16_t>(suffixBytes / 32);
        const int64_t payload = payloadBytes / 4;
        const int64_t pitch = pitchBytes / 4;
        for (int64_t group = 0; group < groups; ++group) {
            const int64_t offset = group * batch;
            const int64_t left = owned - offset;
            const int64_t rows = left < batch ? left : batch;
            const int64_t base = first + offset;
            auto data = packed[static_cast<uint32_t>(group & 1) * slot];
            load.blockCount = static_cast<uint16_t>(rows);
            DataCopy(data, src[base * payload], load);
            if (group > 0) WaitFlag<HardEvent::MTE3_MTE2>(stored);
            SetFlag<HardEvent::MTE2_MTE3>(loaded);
            WaitFlag<HardEvent::MTE2_MTE3>(loaded);
            DataCopy(dst[base * pitch], data, static_cast<uint32_t>(rows * pitch));
            if (group + 1 < groups) SetFlag<HardEvent::MTE3_MTE2>(stored);
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR output, int64_t slabs,
                               int64_t payloadBytes, int64_t suffixBytes,
                               uint32_t tileBytes, int64_t payloadTiles,
                               int64_t tilesPerSlab) {
        src.SetGlobalBuffer((__gm__ float*)input);
        dst.SetGlobalBuffer((__gm__ float*)output);
        // Each payload word is read once. Keep large, one-pass reads from
        // replacing data in L2. The destination uses normal write caching.
        // This budget is a policy boundary shared with the GEMV kernels.
        constexpr int64_t readBudget = 128LL << 20;
        if (payloadBytes > 0 && slabs > readBudget / payloadBytes)
            src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if (payloadBytes + suffixBytes <= tileBytes / 2 && slabs > GetBlockNum()) {
            Packed(slabs, payloadBytes, suffixBytes, tileBytes);
            return;
        }
        pipe.InitBuffer(queue, 2, tileBytes);
        pipe.InitBuffer(zeros, 32768);
        const int64_t payload = payloadBytes / 4;
        const int64_t suffix = suffixBytes / 4;
        const int64_t tile = tileBytes / 4;
        const int64_t total = slabs * tilesPerSlab;
        const int64_t cores = GetBlockNum();
        const int64_t core = GetBlockIdx();
        const int64_t share = total / cores;
        const int64_t extra = total % cores;
        const int64_t begin = core * share + (core < extra ? core : extra);
        const int64_t end = begin + share + (core < extra);
        auto zero = zeros.Get<float>();
        bool ready = false;
        int64_t pendingOffset = 0;
        uint32_t pendingCount = 0;
        int64_t slab = begin / tilesPerSlab;
        int64_t part = begin % tilesPerSlab;
        int64_t sourceBase = slab * payload;
        int64_t targetBase = slab * (payload + suffix);
        for (int64_t index = begin; index < end; ++index) {
            if (part < payloadTiles) {
                const int64_t offset = part * tile;
                const int64_t left = payload - offset;
                const uint32_t count = left < tile ? left : tile;
                auto data = queue.AllocTensor<float>();
                DataCopy(data, src[sourceBase + offset], count);
                queue.EnQue(data);
                if (pendingCount) Drain(pendingOffset, pendingCount);
                pendingOffset = targetBase + offset;
                pendingCount = count;
            } else {
                if (!ready) {
                    const uint32_t fill = suffix < 8192 ? (suffix + 63) / 64 * 64 : 8192;
                    Duplicate(zero, 0.0f, static_cast<int32_t>(fill));
                    auto event = pipe.FetchEventID(HardEvent::V_MTE3);
                    SetFlag<HardEvent::V_MTE3>(event);
                    WaitFlag<HardEvent::V_MTE3>(event);
                    ready = true;
                }
                const int64_t offset = (part - payloadTiles) * 8192;
                const int64_t left = suffix - offset;
                const uint32_t count = left < 8192 ? left : 8192;
                DataCopy(dst[targetBase + payload + offset], zero, count);
            }
            if (++part == tilesPerSlab) {
                part = 0;
                sourceBase += payload;
                targetBase += payload + suffix;
            }
        }
        if (pendingCount) Drain(pendingOffset, pendingCount);
    }
};

extern "C" __global__ __aicore__ void dense_pad(GM_ADDR input, GM_ADDR output,
    int64_t slabs, int64_t payloadBytes, int64_t suffixBytes, uint32_t tileBytes,
    int64_t payloadTiles, int64_t tilesPerSlab) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DensePad kernel;
    kernel.Run(input, output, slabs, payloadBytes, suffixBytes, tileBytes, payloadTiles, tilesPerSlab);
}
