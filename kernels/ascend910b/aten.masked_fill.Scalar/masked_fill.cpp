#include "kernel_operator.h"

using namespace AscendC;

template <typename T>
__aicore__ inline void LoadTile(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    uint32_t bytes = count * sizeof(T);
    if ((bytes & 31) == 0 && (reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 31) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, params, pad);
    }
}

__aicore__ inline void StoreTile(GlobalTensor<float> dst, LocalTensor<float> src, uint32_t count) {
    if ((count & 7) == 0 && (reinterpret_cast<uint64_t>(dst.GetPhyAddr()) & 31) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPad(dst, src, params);
    }
}

__aicore__ inline void PackMask(LocalTensor<uint8_t> bits, LocalTensor<half> temp,
                               LocalTensor<uint8_t> mask, uint32_t count) {
    uint32_t lanes = (count + 127) & ~127u;
    Cast(temp, mask, RoundMode::CAST_NONE, lanes);
    PipeBarrier<PIPE_V>();
    CompareScalar(bits, temp, static_cast<half>(0), CMPMODE::NE, lanes);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void SelectFill(LocalTensor<float> output, LocalTensor<uint8_t> bits,
                                 LocalTensor<float> fill, LocalTensor<float> input, uint32_t count) {
    Select(output, bits, fill, input, SELMODE::VSEL_TENSOR_TENSOR_MODE, (count + 63) & ~63u);
}

extern "C" __global__ __aicore__ void masked_tiny(GM_ADDR input, GM_ADDR mask, GM_ADDR output,
                                                 uint32_t count, float value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> inputGm, outputGm;
    GlobalTensor<uint8_t> maskGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), count);
    maskGm.SetGlobalBuffer(mask, count);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), count);

    constexpr uint32_t capacity = 1024;
    LocalTensor<float> source(TPosition::VECIN, 0, capacity);
    LocalTensor<uint8_t> raw(TPosition::VECIN, 4 * capacity, capacity);
    LocalTensor<half> temp(TPosition::VECCALC, 5 * capacity, capacity);
    LocalTensor<uint8_t> bits(TPosition::VECCALC, 7 * capacity, capacity / 8);
    LocalTensor<float> fill(TPosition::VECCALC, 8 * capacity, capacity);
    LocalTensor<float> result(TPosition::VECOUT, 12 * capacity, capacity);

    LoadTile(raw, maskGm, count);
    LoadTile(source, inputGm, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Duplicate(fill, value, (count + 63) & ~63u);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    PackMask(bits, temp, raw, count);
    SelectFill(result, bits, fill, source, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreTile(outputGm, result, count);
}

constexpr uint32_t tileSize = 4096;

template <bool expanded>
class MaskedStream {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR mask, GM_ADDR output, float value) {
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input));
        maskGm.SetGlobalBuffer(mask);
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
        pipe.InitBuffer(maskQueue, 1, tileSize);
        pipe.InitBuffer(outputQueue, 2, tileSize * sizeof(float));
        if constexpr (expanded) {
            pipe.InitBuffer(rowBuffer, tileSize * sizeof(float));
            pipe.InitBuffer(offsetBuffer, tileSize * sizeof(uint32_t));
            pipe.InitBuffer(channelQueue, 1, tileSize / 64 * 8 * sizeof(float));
        } else {
            pipe.InitBuffer(inputQueue, 2, tileSize * sizeof(float));
        }
        pipe.InitBuffer(castBuffer, tileSize * sizeof(half));
        pipe.InitBuffer(bitBuffer, tileSize / 8);
        pipe.InitBuffer(fillBuffer, tileSize * sizeof(float));
        Duplicate(fillBuffer.Get<float>(), value, tileSize);
    }

    __aicore__ inline void PrepareMask(int64_t offset, uint32_t count) {
        auto raw = maskQueue.AllocTensor<uint8_t>();
        LoadTile(raw, maskGm[offset], count);
        maskQueue.EnQue(raw);
        raw = maskQueue.DeQue<uint8_t>();
        PipeBarrier<PIPE_V>();
        PackMask(bitBuffer.Get<uint8_t>(), castBuffer.Get<half>(), raw, count);
        maskQueue.FreeTensor(raw);
    }

    __aicore__ inline void Write(LocalTensor<float> source, int64_t offset, uint32_t count) {
        auto result = outputQueue.AllocTensor<float>();
        SelectFill(result, bitBuffer.Get<uint8_t>(), fillBuffer.Get<float>(), source, count);
        outputQueue.EnQue(result);
        if constexpr (!expanded) {
            inputQueue.FreeTensor(source);
        }
        result = outputQueue.DeQue<float>();
        StoreTile(outputGm[offset], result, count);
        outputQueue.FreeTensor(result);
    }

    __aicore__ inline void Dense(int64_t planes, int64_t period) {
        int64_t segments = (period - 1) / tileSize + 1;
        int64_t blocks = GetBlockNum();
        int64_t block = GetBlockIdx();
        for (int64_t segment = block % segments; segment < segments; segment += blocks) {
            int64_t start = segment * tileSize;
            uint32_t count = period - start < tileSize ? period - start : tileSize;
            int64_t peers = (blocks - 1 - segment % blocks) / segments + 1;
            int64_t lane = block / segments;
            int64_t first = planes / peers * lane + (lane < planes % peers ? lane : planes % peers);
            int64_t length = planes / peers + (lane < planes % peers);
            if (length == 0) continue;
            PrepareMask(start, count);
            for (int64_t plane = first; plane < first + length; ++plane) {
                int64_t offset = plane * period + start;
                auto source = inputQueue.AllocTensor<float>();
                LoadTile(source, inputGm[offset], count);
                inputQueue.EnQue(source);
                source = inputQueue.DeQue<float>();
                Write(source, offset, count);
            }
        }
    }

    __aicore__ inline void GroupedRows(int64_t planes, int64_t rows, int64_t width, int64_t rowStride,
                                      int64_t innerSize, int64_t innerStride) {
        int64_t rowsPerTile = tileSize / width;
        int64_t tiles = (rows - 1) / rowsPerTile + 1;
        int64_t groups = planes / 8;
        int64_t blocks = GetBlockNum();
        int64_t block = GetBlockIdx();
        auto offsets = offsetBuffer.Get<uint32_t>();
        auto source = rowBuffer.Get<float>();
        uint32_t offsetRows = rows < rowsPerTile ? rows : rowsPerTile;
        for (uint32_t row = 0; row < offsetRows; ++row) {
            Duplicate(offsets[row * width], row * 32u, static_cast<int32_t>(width));
        }
        PipeBarrier<PIPE_V>();
        for (int64_t tile = block % tiles; tile < tiles; tile += blocks) {
            int64_t peers = (blocks - 1 - tile % blocks) / tiles + 1;
            int64_t lane = block / tiles;
            if (lane >= groups) continue;
            int64_t firstRow = tile * rowsPerTile;
            uint32_t groupRows = rows - firstRow < rowsPerTile ? rows - firstRow : rowsPerTile;
            uint32_t count = groupRows * width;
            int64_t start = firstRow * width;
            PrepareMask(start, count);
            DataCopyExtParams params{static_cast<uint16_t>(groupRows), 32,
                                     static_cast<uint32_t>((rowStride - 8) * 4), 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            for (int64_t group = lane; group < groups; group += peers) {
                int64_t inner = group % innerSize;
                int64_t outer = group / innerSize * 8;
                int64_t base = outer + inner * innerStride + firstRow * rowStride;
                auto channels = channelQueue.AllocTensor<float>();
                DataCopyPad(channels, inputGm[base], params, pad);
                channelQueue.EnQue(channels);
                channels = channelQueue.DeQue<float>();
                for (uint32_t channel = 0; channel < 8; ++channel) {
                    int64_t plane = (outer + channel) * innerSize + inner;
                    PipeBarrier<PIPE_V>();
                    Gather(source, channels, offsets, channel * 4u, count);
                    PipeBarrier<PIPE_V>();
                    Write(source, plane * rows * width + start, count);
                }
                channelQueue.FreeTensor(channels);
            }
        }
    }

    __aicore__ inline void Rows(int64_t planes, int64_t rows, int64_t width, int64_t rowStride,
                               int64_t innerSize, int64_t innerStride, int64_t outerStride,
                               GM_ADDR metadata, int64_t prefixRank) {
        if (prefixRank == 2 && outerStride == 1 && rowStride >= 8 && (rowStride & 7) == 0 &&
            rowStride - 8 <= 0xffffffffLL / 4 && ((planes / innerSize) & 7) == 0 &&
            width <= tileSize && (width & 63) == 0) {
            GroupedRows(planes, rows, width, rowStride, innerSize, innerStride);
            return;
        }
        int64_t rowsPerTile = width <= tileSize && (width & 7) == 0 ? tileSize / width : 1;
        int64_t groups = (rows - 1) / rowsPerTile + 1;
        int64_t columns = (width - 1) / tileSize + 1;
        int64_t segments = groups * columns;
        int64_t blocks = GetBlockNum();
        int64_t block = GetBlockIdx();
        auto source = rowBuffer.Get<float>();
        auto meta = reinterpret_cast<__gm__ int64_t *>(metadata);
        for (int64_t segment = block % segments; segment < segments; segment += blocks) {
            int64_t firstRow = segment / columns * rowsPerTile;
            int64_t column = segment % columns * tileSize;
            uint32_t groupRows = rows - firstRow < rowsPerTile ? rows - firstRow : rowsPerTile;
            uint32_t span = width - column < tileSize ? width - column : tileSize;
            uint32_t count = groupRows * span;
            int64_t start = firstRow * width + column;
            int64_t peers = (blocks - 1 - segment % blocks) / segments + 1;
            int64_t lane = block / segments;
            int64_t first = planes / peers * lane + (lane < planes % peers ? lane : planes % peers);
            int64_t length = planes / peers + (lane < planes % peers);
            if (length == 0) continue;
            PrepareMask(start, count);
            for (int64_t plane = first; plane < first + length; ++plane) {
                int64_t base = 0;
                if (prefixRank <= 2) {
                    base = plane / innerSize * outerStride + plane % innerSize * innerStride;
                } else {
                    int64_t remaining = plane;
                    for (int64_t axis = prefixRank - 1; axis >= 0; --axis) {
                        int64_t extent = meta[2 * axis];
                        base += remaining % extent * meta[2 * axis + 1];
                        remaining /= extent;
                    }
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t row = 0; row < groupRows; ++row) {
                    float scalar = inputGm.GetValue(base + (firstRow + row) * rowStride);
                    Duplicate(source[row * span], scalar, span);
                }
                PipeBarrier<PIPE_V>();
                Write(source, plane * rows * width + start, count);
            }
        }
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, 1> maskQueue;
    TQue<TPosition::VECIN, 1> channelQueue;
    TQue<TPosition::VECIN, 2> inputQueue;
    TQue<TPosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> castBuffer, bitBuffer, fillBuffer, rowBuffer;
    TBuf<TPosition::VECCALC> offsetBuffer;
    GlobalTensor<float> inputGm, outputGm;
    GlobalTensor<uint8_t> maskGm;
};

extern "C" __global__ __aicore__ void masked_dense(GM_ADDR input, GM_ADDR mask, GM_ADDR output,
                                                  int64_t planes, int64_t period, float value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MaskedStream<false> kernel;
    kernel.Init(input, mask, output, value);
    kernel.Dense(planes, period);
}

extern "C" __global__ __aicore__ void masked_rows(GM_ADDR input, GM_ADDR mask, GM_ADDR output,
                                                 int64_t planes, int64_t rows, int64_t width,
                                                 int64_t rowStride, int64_t innerSize,
                                                 int64_t innerStride, int64_t outerStride,
                                                 GM_ADDR metadata, int64_t prefixRank, float value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MaskedStream<true> kernel;
    kernel.Init(input, mask, output, value);
    kernel.Rows(planes, rows, width, rowStride, innerSize, innerStride, outerStride, metadata, prefixRank);
}
