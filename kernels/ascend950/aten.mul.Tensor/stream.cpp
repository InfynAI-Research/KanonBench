#include "row_quads.h"
#include "vector_io.h"

namespace {
constexpr uint32_t streamTile = 4096;
constexpr uint32_t tileEdge = 64;
class RowScale {
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputs;
    TQue<TPosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scaleBuffer;
    TBuf<TPosition::VECCALC> offsetBuffer, expandedBuffer;
    GlobalTensor<float> source, scales, destination;

    __aicore__ inline void makeOffsets(uint32_t width) {
        int32_t shift = 0;
        while (width > 1) {
            width >>= 1;
            ++shift;
        }
        auto offsets = offsetBuffer.Get<int32_t>();
        CreateVecIndex(offsets, int32_t(0), streamTile);
        PipeBarrier<PIPE_V>();
        ShiftRight(offsets, offsets, shift, streamTile);
        PipeBarrier<PIPE_V>();
        Muls(offsets, offsets, static_cast<int32_t>(sizeof(float)), streamTile);
        PipeBarrier<PIPE_V>();
    }

public:
    __aicore__ static inline void scaleAligned(LocalTensor<float> product, LocalTensor<float> values,
                                       LocalTensor<float> factors, uint32_t first,
                                       uint32_t rows, uint32_t width) {
        auto inputPtr = reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr());
        auto outputPtr = reinterpret_cast<__ubuf__ float*>(product.GetPhyAddr());
        auto factorPtr = reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()) + first;
        uint16_t rowCount = static_cast<uint16_t>(rows);
        uint16_t vectors = static_cast<uint16_t>(width / 64);
        __VEC_SCOPE__ {
            Reg::RegTensor<float> factor, value, result;
            Reg::MaskReg mask = Reg::CreateMask<float>();
            for (uint16_t row = 0; row < rowCount; ++row) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, factorPtr + row);
                for (uint16_t vector = 0; vector < vectors; ++vector) {
                    uint32_t index = row * width + vector * 64;
                    Reg::LoadAlign<float>(value, inputPtr + index);
                    Reg::Mul<float>(result, value, factor, mask);
                    Reg::StoreAlign<float>(outputPtr + index, result, mask);
                }
            }
        }
    }

private:
    template <bool expand, bool aligned = false>
    __aicore__ inline void process(int64_t offset, uint32_t rows, uint32_t width,
                                    LocalTensor<float> factors, uint32_t first) {
        uint32_t count = rows * width;
        auto incoming = inputs.AllocTensor<float>();
        loadTile(incoming, source[offset], count);
        inputs.EnQue(incoming);
        auto values = inputs.DeQue<float>();
        auto product = outputs.AllocTensor<float>();
        if constexpr (aligned) {
            scaleAligned(product, values, factors, first, rows, width);
        } else if constexpr (expand) {
            auto expanded = expandedBuffer.Get<float>();
            auto offsets = offsetBuffer.Get<uint32_t>();
            Gather(expanded, factors, offsets, static_cast<uint32_t>(first * sizeof(float)), count);
            PipeBarrier<PIPE_V>();
            Mul(product, values, expanded, count);
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t row = 0; row < rows; ++row) {
                uint32_t start = row * width;
                Muls(product[start], values[start], factors.GetValue(first + row), width);
            }
        }
        outputs.EnQue(product);
        inputs.FreeTensor(values);
        auto outgoing = outputs.DeQue<float>();
        storeTile(destination[offset], outgoing, count);
        outputs.FreeTensor(outgoing);
    }

public:
    __aicore__ inline void run(GM_ADDR left, GM_ADDR right, GM_ADDR result, int64_t rows, int64_t width) {
        int64_t block = GetBlockIdx();
        int64_t blocks = GetBlockNum();
        int64_t begin = rows * block / blocks;
        int64_t end = rows * (block + 1) / blocks;
        source = globalView<float>(left);
        scales = globalView<float>(right);
        destination = globalView<float>(result);
        pipe.InitBuffer(inputs, 2, streamTile * sizeof(float));
        pipe.InitBuffer(outputs, 2, streamTile * sizeof(float));
        pipe.InitBuffer(scaleBuffer, streamTile * sizeof(float));
        auto factors = scaleBuffer.Get<float>();
        uint32_t group = width <= streamTile && width % 8 == 0 ? streamTile / width : 1;
        bool aligned = width >= 64 && width <= streamTile && width % 64 == 0;
        if (aligned || (width >= 8 && width <= streamTile && (width & (width - 1)) == 0)) {
            if (!aligned) {
                pipe.InitBuffer(offsetBuffer, streamTile * sizeof(uint32_t));
                pipe.InitBuffer(expandedBuffer, streamTile * sizeof(float));
                makeOffsets(static_cast<uint32_t>(width));
            }
            for (int64_t base = begin; base < end; base += streamTile) {
                uint32_t batch = end - base < streamTile ? end - base : streamTile;
                loadTile(factors, scales[base], batch);
                auto ready = pipe.FetchEventID(HardEvent::MTE2_V);
                SetFlag<HardEvent::MTE2_V>(ready);
                WaitFlag<HardEvent::MTE2_V>(ready);
                for (uint32_t row = 0; row < batch; row += group) {
                    uint32_t valid = batch - row < group ? batch - row : group;
                    if (aligned) {
                        process<false, true>((base + row) * width, valid, width, factors, row);
                    } else {
                        process<true>((base + row) * width, valid, width, factors, row);
                    }
                }
                if (end - base > streamTile) {
                    auto reuse = pipe.FetchEventID(HardEvent::V_MTE2);
                    SetFlag<HardEvent::V_MTE2>(reuse);
                    WaitFlag<HardEvent::V_MTE2>(reuse);
                }
            }
            return;
        }
        for (int64_t base = begin; base < end; base += streamTile) {
            uint32_t batch = end - base < streamTile ? end - base : streamTile;
            loadTile(factors, scales[base], batch);
            synchronizeTile<HardEvent::MTE2_S>();
            for (uint32_t row = 0; row < batch; row += group) {
                uint32_t valid = batch - row < group ? batch - row : group;
                for (int64_t col = 0; col < width; col += streamTile) {
                    uint32_t length = width - col < streamTile ? width - col : streamTile;
                    process<false>((base + row) * width + col, valid, length, factors, row);
                }
            }
            if (end - base > streamTile) synchronizeTile<HardEvent::S_MTE2>();
        }
    }
};

class TiledProduct {
    TPipe pipe;
    TQue<TPosition::VECIN, 2> leftQueue, rightQueue;
    TQue<TPosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> offsetBuffer;
    GlobalTensor<float> left, right, result;

    __aicore__ inline void read(TQue<TPosition::VECIN, 2>& queue, GlobalTensor<float> source,
                                int64_t stride, uint32_t height, uint32_t width) {
        auto tile = queue.AllocTensor<float>();
        DataCopyExtParams params{static_cast<uint16_t>(width), static_cast<uint32_t>(height * sizeof(float)),
                                 (stride - height) * 4, (tileEdge - height) / 8, 0};
        DataCopyPad(tile, source, params, DataCopyPadExtParams<float>{});
        queue.EnQue(tile);
    }

    __aicore__ inline void makeOffsets() {
        auto offsets = offsetBuffer.Get<int32_t>();
        CreateVecIndex(offsets, int32_t(0), tileEdge);
        PipeBarrier<PIPE_V>();
        Muls(offsets, offsets, static_cast<int32_t>(tileEdge * sizeof(float)), tileEdge);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 1; row < tileEdge; ++row) {
            Adds(offsets[row * tileEdge], offsets, static_cast<int32_t>(row * sizeof(float)), tileEdge);
        }
        PipeBarrier<PIPE_V>();
    }

public:
    __aicore__ inline void run(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output, int64_t outer, int64_t inner,
                              int64_t height, int64_t width, int64_t leftOuter, int64_t leftInner,
                              int64_t leftPitch, int64_t rightOuter, int64_t rightInner, int64_t rightPitch) {
        left = globalView<float>(lhs);
        right = globalView<float>(rhs);
        result = globalView<float>(output);
        pipe.InitBuffer(leftQueue, 2, streamTile * sizeof(float));
        pipe.InitBuffer(rightQueue, 2, streamTile * sizeof(float));
        pipe.InitBuffer(outputQueue, 2, streamTile * sizeof(float));
        pipe.InitBuffer(offsetBuffer, streamTile * sizeof(uint32_t));
        makeOffsets();
        auto offsets = offsetBuffer.Get<uint32_t>();
        int64_t rowTiles = (height + tileEdge - 1) / tileEdge;
        int64_t colTiles = (width + tileEdge - 1) / tileEdge;
        int64_t tiles = outer * inner * rowTiles * colTiles;
        for (int64_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            int64_t col = tile % colTiles * tileEdge;
            int64_t row = tile / colTiles % rowTiles * tileEdge;
            int64_t plane = tile / (rowTiles * colTiles);
            int64_t major = plane / inner;
            int64_t minor = plane % inner;
            uint32_t validRows = height - row < tileEdge ? height - row : tileEdge;
            uint32_t validCols = width - col < tileEdge ? width - col : tileEdge;
            read(leftQueue, left[major * leftOuter + minor * leftInner + row + col * leftPitch],
                 leftPitch, validRows, validCols);
            read(rightQueue, right[major * rightOuter + minor * rightInner + row + col * rightPitch],
                 rightPitch, validRows, validCols);
            auto first = leftQueue.DeQue<float>();
            auto second = rightQueue.DeQue<float>();
            auto product = outputQueue.AllocTensor<float>();
            if (validRows == tileEdge) {
                Mul(first, first, second, validCols * tileEdge);
            } else {
                for (uint32_t lane = 0; lane < validCols; ++lane) {
                    uint32_t start = lane * tileEdge;
                    Mul(first[start], first[start], second[start], validRows);
                }
            }
            PipeBarrier<PIPE_V>();
            if (validCols == tileEdge) {
                Gather(product, first, offsets, 0, validRows * tileEdge);
            } else {
                for (uint32_t lane = 0; lane < validRows; ++lane) {
                    uint32_t start = lane * tileEdge;
                    Gather(product[start], first, offsets[start], 0, validCols);
                }
            }
            outputQueue.EnQue(product);
            leftQueue.FreeTensor(first);
            rightQueue.FreeTensor(second);
            auto outgoing = outputQueue.DeQue<float>();
            int64_t target = (plane * height + row) * width + col;
            DataCopyExtParams params{static_cast<uint16_t>(validRows), static_cast<uint32_t>(validCols * sizeof(float)),
                                     (tileEdge - validCols) / 8, (width - validCols) * 4, 0};
            DataCopyPad(result[target], outgoing, params);
            outputQueue.FreeTensor(outgoing);
        }
    }
};
}

extern "C" __global__ __aicore__ void mul_stream_rows(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                                                    uint32_t groups, uint32_t width) {
    constexpr uint32_t slotBytes = streamTile * sizeof(float);
    static_assert(5 * slotBytes <= 203136);
    LocalTensor<float> inputs(TPosition::VECIN, 0, 2 * streamTile);
    LocalTensor<float> outputs(TPosition::VECOUT, 2 * slotBytes, 2 * streamTile);
    LocalTensor<float> factors(TPosition::VECIN, 4 * slotBytes, streamTile);
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    const uint32_t begin = (groups * block / blocks) * 8;
    const uint32_t rows = (groups * (block + 1) / blocks) * 8 - begin;
    const uint32_t step = streamTile / width;
    auto source = globalView<float>(left);
    auto destination = globalView<float>(result);
    auto scales = globalView<float>(right);
    DataCopy(factors, scales[begin], rows);
    for (uint32_t first = 0, tile = 0; first < rows; first += step, ++tile) {
        const auto event = (tile & 1) ? EVENT_ID1 : EVENT_ID0;
        const uint32_t slot = (tile & 1) * streamTile;
        const uint32_t valid = rows - first < step ? rows - first : step;
        const uint32_t count = valid * width;
        const uint32_t offset = (begin + first) * width;
        auto values = inputs[slot];
        auto product = outputs[slot];
        if (tile >= 2) WaitFlag<HardEvent::V_MTE2>(event);
        DataCopy(values, source[offset], count);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        if (tile >= 2) WaitFlag<HardEvent::MTE3_V>(event);
        const uint32_t grouped = width % pairLanes == 0 ? valid / 4 * 4 : 0;
        if (grouped) scaleRowQuads(product, values, factors, first, grouped, width);
        if (grouped < valid) {
            const uint32_t tail = grouped * width;
            RowScale::scaleAligned(product[tail], values[tail], factors, first + grouped,
                                   valid - grouped, width);
        }
        if (first + 2 * step < rows) SetFlag<HardEvent::V_MTE2>(event);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopy(destination[offset], product, count);
        if (first + 2 * step < rows) SetFlag<HardEvent::MTE3_V>(event);
    }
}

extern "C" __global__ __aicore__ void mul_resident_rows(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                                                        uint32_t baseGroups, uint32_t extraBlocks,
                                                        uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t depth=3;
    constexpr uint32_t tile=8192;
    constexpr uint32_t cap=depth*tile;
    constexpr uint32_t maxRows=1024;
    static_assert((2*cap+maxRows)*sizeof(float)<=203136);
    LocalTensor<float> values(TPosition::VECIN,0,cap);
    LocalTensor<float> product(TPosition::VECOUT,cap*4,cap);
    LocalTensor<float> factors(TPosition::VECIN,cap*8,maxRows);
    const uint32_t block=GetBlockIdx();
    const uint32_t first=8*(block*baseGroups+(block<extraBlocks?block:extraBlocks));
    const uint32_t rows=8*(baseGroups+(block<extraBlocks));
    const uint32_t start=first*width;
    const uint32_t step=(tile/width/4)*4;
    auto x=globalView<float>(left);
    auto y=globalView<float>(result);
    x.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(factors,globalView<float>(right)[first],rows);
    uint32_t taken=0;
    for(uint32_t i=0; i<rows+(depth-1)*step; i+=step) {
        if (i<rows) {
            const uint32_t slot=(i/step)%depth;
            const uint32_t n=rows-i<step?rows-i:step;
            if (i>=depth*step) WaitFlag<HardEvent::V_MTE2>(slot);
            DataCopy(values[slot*tile],x[start+i*width],n*width);
            SetFlag<HardEvent::MTE2_V>(slot);
        }
        if(i>=(depth-1)*step) {
            const uint32_t slot=(taken/step)%depth;
            const uint32_t n=rows-taken<step?rows-taken:step;
            WaitFlag<HardEvent::MTE2_V>(slot);
            if(taken>=depth*step) WaitFlag<HardEvent::MTE3_V>(slot);
            scaleRowQuads(product[slot*tile],values[slot*tile],factors,taken,n,width);
            if(taken+depth*step<rows) SetFlag<HardEvent::V_MTE2>(slot);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopy(y[start+taken*width],product[slot*tile],n*width);
            if(taken+depth*step<rows) SetFlag<HardEvent::MTE3_V>(slot);
            taken+=step;
        }
    }
}

extern "C" __global__ __aicore__ void mul_rows(GM_ADDR left, GM_ADDR right, GM_ADDR result, int64_t rows, int64_t width) {
    RowScale kernel;
    kernel.run(left, right, result, rows, width);
}

extern "C" __global__ __aicore__ void mul_tiled(GM_ADDR left, GM_ADDR right, GM_ADDR result, int64_t outer,
    int64_t inner, int64_t height, int64_t width, int64_t leftOuter, int64_t leftInner, int64_t leftPitch,
    int64_t rightOuter, int64_t rightInner, int64_t rightPitch) {
    TiledProduct kernel;
    kernel.run(left, right, result, outer, inner, height, width, leftOuter, leftInner, leftPitch,
               rightOuter, rightInner, rightPitch);
}
