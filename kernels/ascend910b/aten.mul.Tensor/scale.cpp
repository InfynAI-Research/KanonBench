#include "kernel_operator.h"

#define KANON_TUNE_TILE_N 8192

using namespace AscendC;

namespace {
constexpr uint32_t scaleCapacity = 256;
constexpr uint32_t vectorLanes = 64;
constexpr uint32_t fixedTileSize = 4096;

__aicore__ inline int64_t smaller(int64_t left, int64_t right) {
    return left < right ? left : right;
}

__aicore__ inline void loadFloats(LocalTensor<float> dest, GlobalTensor<float> source, uint32_t count) {
    if ((count & 7) == 0) {
        DataCopy(dest, source, count);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(dest, source, params, pad);
    }
}

__aicore__ inline void storeFloats(GlobalTensor<float> dest, LocalTensor<float> source, uint32_t count) {
    if ((count & 7) == 0) {
        DataCopy(dest, source, count);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPad(dest, source, params);
    }
}

template<uint32_t tileSize>
class RowPipeline {
    static_assert(tileSize >= fixedTileSize && tileSize <= 8192 && tileSize % vectorLanes == 0);
    GlobalTensor<float> input;
    GlobalTensor<float> scales;
    GlobalTensor<float> output;
    static constexpr uint32_t tileBytes = tileSize * sizeof(float);
    static constexpr uint32_t factorBytes = scaleCapacity * sizeof(float);
    static_assert(4 * tileBytes + 9 * factorBytes + 32 <= 157280);
    static_assert(tileBytes % 32 == 0 && factorBytes % 32 == 0 && tileSize / vectorLanes <= 255);

    __aicore__ inline void prefetchRows(int64_t position, uint32_t count, uint32_t slot) {
        LocalTensor<float> incoming(TPosition::VECIN, slot * tileBytes, tileSize);
        DataCopy(incoming, input[position], count);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
    }

public:
    __aicore__ inline void run(GM_ADDR dense, GM_ADDR scaleAddr, GM_ADDR result,
                               int64_t first, int64_t last, uint32_t width) {
        input.SetGlobalBuffer((__gm__ float*)dense);
        scales.SetGlobalBuffer((__gm__ float*)scaleAddr);
        output.SetGlobalBuffer((__gm__ float*)result);
        const uint32_t rowsPerTile = tileSize / width;
        const uint8_t rowStride = static_cast<uint8_t>(width / 8);
        const BinaryRepeatParams strides{1, 1, 0, rowStride, rowStride, 1};
        LocalTensor<float> factors(TPosition::VECIN, 4 * tileBytes, scaleCapacity);
        LocalTensor<float> expanded(TPosition::VECCALC, 4 * tileBytes + factorBytes + 32, scaleCapacity * 8);
        uint32_t slot = 0;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        while (first < last) {
            const uint32_t rows = smaller(last - first, scaleCapacity);
            if (rows & 7) {
                DataCopyExtParams params{1, rows * 4, 0, 0, 0};
                DataCopyPadExtParams<float> pad{true, 0, static_cast<uint8_t>(8 - (rows & 7)), 0.0f};
                DataCopyPad(factors, scales[first], params, pad);
            } else {
                DataCopy(factors, scales[first], rows);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot));
            prefetchRows(first * width, smaller(rows, rowsPerTile) * width, slot);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            Brcb(expanded, factors, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
            PipeBarrier<PIPE_V>();
            if (first + rows < last) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            SetMaskNorm();
            SetVectorMask<float>(0, ~uint64_t{0});
            for (uint32_t rowOffset = 0; rowOffset < rows; rowOffset += rowsPerTile) {
                const uint32_t tileRows = smaller(rows - rowOffset, rowsPerTile);
                const uint32_t count = tileRows * width;
                const int64_t position = (first + rowOffset) * width;
                const uint32_t remaining = rows - rowOffset - tileRows;
                if (remaining) {
                    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(slot ^ 1));
                    prefetchRows(position + count, smaller(remaining, rowsPerTile) * width, slot ^ 1);
                }
                LocalTensor<float> source(TPosition::VECIN, slot * tileBytes, tileSize);
                LocalTensor<float> dest(TPosition::VECOUT, (2 + slot) * tileBytes, tileSize);
                const event_t id = static_cast<event_t>(slot);
                WaitFlag<HardEvent::MTE2_V>(id);
                WaitFlag<HardEvent::MTE3_V>(id);
                for (uint32_t column = 0; column < width; column += vectorLanes) {
                    Mul<float,false>(dest[column], source[column], expanded[8 * rowOffset],
                                     MASK_PLACEHOLDER, static_cast<uint8_t>(tileRows), strides);
                }
                SetFlag<HardEvent::V_MTE2>(id);
                SetFlag<HardEvent::V_MTE3>(id);
                WaitFlag<HardEvent::V_MTE3>(id);
                DataCopy(output[position], dest, count);
                SetFlag<HardEvent::MTE3_V>(id);
                slot ^= 1;
            }
            ResetMask();
            first += rows;
            if (first < last) {
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            }
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
};

class WideGroupPipeline {
    static constexpr uint32_t tileBytes = fixedTileSize * sizeof(float);
    static_assert(tileBytes % 32 == 0 && 4 * tileBytes <= 157280);
    GlobalTensor<float> input;
    GlobalTensor<float> scales;
    GlobalTensor<float> output;

    __aicore__ inline void prefetch(int64_t tile, uint32_t slot) {
        LocalTensor<float> incoming(TPosition::VECIN, slot * tileBytes, fixedTileSize);
        const event_t id = static_cast<event_t>(slot);
        WaitFlag<HardEvent::V_MTE2>(id);
        DataCopy(incoming, input[tile * fixedTileSize], fixedTileSize);
        SetFlag<HardEvent::MTE2_V>(id);
    }

public:
    __aicore__ inline void run(GM_ADDR dense, GM_ADDR factors, GM_ADDR result,
                               int64_t groups, int64_t tilesPerGroup) {
        const int64_t core = GetBlockIdx();
        const int64_t cores = GetBlockNum();
        const int64_t tiles = groups * tilesPerGroup;
        int64_t tile = tiles * core / cores;
        const int64_t end = tiles * (core + 1) / cores;
        if (tile >= end) return;
        input.SetGlobalBuffer((__gm__ float*)dense);
        scales.SetGlobalBuffer((__gm__ float*)factors);
        output.SetGlobalBuffer((__gm__ float*)result);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        uint32_t slot = 0;
        prefetch(tile, slot);
        int64_t group = tile / tilesPerGroup;
        while (tile < end) {
            const int64_t stop = smaller(end, (group + 1) * tilesPerGroup);
            const float factor = scales.GetValue(group);
            for (; tile < stop; ++tile) {
                if (tile + 1 < end) prefetch(tile + 1, slot ^ 1);
                LocalTensor<float> source(TPosition::VECIN, slot * tileBytes, fixedTileSize);
                LocalTensor<float> dest(TPosition::VECOUT, (2 + slot) * tileBytes, fixedTileSize);
                const event_t id = static_cast<event_t>(slot);
                WaitFlag<HardEvent::MTE2_V>(id);
                WaitFlag<HardEvent::MTE3_V>(id);
                Muls(dest, source, factor, static_cast<int32_t>(fixedTileSize));
                SetFlag<HardEvent::V_MTE2>(id);
                SetFlag<HardEvent::V_MTE3>(id);
                WaitFlag<HardEvent::V_MTE3>(id);
                DataCopy(output[tile * fixedTileSize], dest, fixedTileSize);
                SetFlag<HardEvent::MTE3_V>(id);
                slot ^= 1;
            }
            ++group;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
};

template<uint32_t tileSize>
class GroupScale {
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputQueue;
    TQue<TPosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> scaleBuffer;
    GlobalTensor<float> input;
    GlobalTensor<float> scales;
    GlobalTensor<float> output;

public:
    __aicore__ inline void run(GM_ADDR dense, GM_ADDR factors, GM_ADDR result, int64_t groups,
                               int64_t width, int64_t stride, float scalar, uint32_t hostScalar) {
        const int64_t core = GetBlockIdx();
        const int64_t cores = GetBlockNum();
        const int64_t total = groups * width;
        int64_t begin;
        int64_t end;
        if (groups >= cores) {
            begin = (groups * core / cores) * width;
            end = (groups * (core + 1) / cores) * width;
        } else {
            const int64_t chunks = (total + vectorLanes - 1) / vectorLanes;
            begin = chunks * core / cores * vectorLanes;
            end = smaller(total, chunks * (core + 1) / cores * vectorLanes);
        }
        if (begin >= end) return;
        input.SetGlobalBuffer((__gm__ float*)dense);
        output.SetGlobalBuffer((__gm__ float*)result);
        if (!hostScalar) scales.SetGlobalBuffer((__gm__ float*)factors);
        pipe.InitBuffer(inputQueue, 2, tileSize * sizeof(float));
        pipe.InitBuffer(outputQueue, 2, tileSize * sizeof(float));
        pipe.InitBuffer(scaleBuffer, scaleCapacity * sizeof(float));
        auto localScales = scaleBuffer.Get<float>();
        int64_t position = begin;
        const int64_t groupEnd = (end - 1) / width + 1;
        while (position < end) {
            const int64_t first = position / width;
            const uint32_t batch = smaller(groupEnd - first, scaleCapacity);
            const int64_t batchEnd = smaller(end, (first + batch) * width);
            if (!hostScalar && stride == 1) {
                loadFloats(localScales, scales[first], batch);
                event_t ready = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
                SetFlag<HardEvent::MTE2_S>(ready);
                WaitFlag<HardEvent::MTE2_S>(ready);
            }
            int64_t group = first;
            int64_t remaining = (group + 1) * width - position;
            float factor = scalar;
            if (!hostScalar) {
                factor = stride == 1 ? localScales.GetValue(0) : scales.GetValue(group * stride);
            }
            while (position < batchEnd) {
                uint32_t count = smaller(tileSize, batchEnd - position);
                if (width & 7) count = smaller(count, remaining);
                auto incoming = inputQueue.AllocTensor<float>();
                loadFloats(incoming, input[position], count);
                inputQueue.EnQue(incoming);
                auto source = inputQueue.DeQue<float>();
                auto dest = outputQueue.AllocTensor<float>();
                uint32_t offset = 0;
                while (offset < count) {
                    const uint32_t length = smaller(remaining, count - offset);
                    Muls(dest[offset], source[offset], factor, static_cast<int32_t>(length));
                    offset += length;
                    remaining -= length;
                    if (remaining == 0 && position + offset < batchEnd) {
                        ++group;
                        remaining = width;
                        if (!hostScalar) {
                            factor = stride == 1 ? localScales.GetValue(group - first)
                                                 : scales.GetValue(group * stride);
                        }
                    }
                }
                outputQueue.EnQue(dest);
                inputQueue.FreeTensor(source);
                auto outgoing = outputQueue.DeQue<float>();
                storeFloats(output[position], outgoing, count);
                outputQueue.FreeTensor(outgoing);
                position += count;
            }
            if (!hostScalar && stride == 1 && position < end) {
                event_t released = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
                SetFlag<HardEvent::S_MTE2>(released);
                WaitFlag<HardEvent::S_MTE2>(released);
            }
        }
    }
};
}

extern "C" __global__ __aicore__ void group_scale(GM_ADDR dense, GM_ADDR factors, GM_ADDR result,
    int64_t groups, int64_t width, int64_t stride, float scalar, uint32_t hostScalar) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (groups * width > 48 * 4096) {
        const int64_t cores = GetBlockNum();
        if (!hostScalar && stride == 1 && groups >= cores && width > 0 &&
            width % vectorLanes == 0 && width / 8 <= 255 && fixedTileSize / width >= 8) {
            const int64_t core = GetBlockIdx();
            RowPipeline<KANON_TUNE_TILE_N> pipeline;
            pipeline.run(dense, factors, result, groups * core / cores,
                         groups * (core + 1) / cores, static_cast<uint32_t>(width));
            return;
        }
        if (!hostScalar && stride == 1 && width >= 2 * fixedTileSize && width % fixedTileSize == 0) {
            WideGroupPipeline pipeline;
            pipeline.run(dense, factors, result, groups, width / fixedTileSize);
            return;
        }
    }
    GroupScale<fixedTileSize> kernel;
    kernel.run(dense, factors, result, groups, width, stride, scalar, hostScalar);
}
