#include "kernel_operator.h"

using namespace AscendC;

namespace {
using BF = bfloat16_t;
constexpr int Tile = 64;
constexpr int HalfRows = 32;
constexpr int TileArea = Tile * Tile;
constexpr int MaxWidth = 256;
constexpr int ScoreOffset = 0;
constexpr int ProbabilityOffset = TileArea;
constexpr int ProductOffset = ProbabilityOffset + TileArea / 2;
constexpr int WorkspaceFloats = ProductOffset + Tile * MaxWidth;
constexpr uint16_t ScoreReady = 0;
constexpr uint16_t ProbabilityReady = 1;
constexpr uint16_t ProductReady = 2;
constexpr uint16_t ProductConsumed = 3;

template <HardEvent event>
__aicore__ inline void synchronize() {
    auto id = GetTPipePtr()->FetchEventID(event);
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

template <pipe_t pipe>
__aicore__ inline void notifyVectors(uint16_t flag) {
    CrossCoreSetFlag<4, pipe>(flag);
    CrossCoreSetFlag<4, pipe>(flag + AscendC::SYNC_FLAG_ID_MAX);
}

__aicore__ inline void awaitVectors(uint16_t flag) {
    CrossCoreWaitFlag<4, PIPE_S>(flag);
    CrossCoreWaitFlag<4, PIPE_S>(flag + AscendC::SYNC_FLAG_ID_MAX);
}

struct PrefillShape {
    int64_t batches, heads, rows, keys, width;
    int64_t queryBatch, queryHead, queryRow;
    int64_t keyBatch, keyHead, valueBatch, valueHead;
    int64_t maskBatch, maskHead, maskRow;
    int64_t blocks;
    float scale;
};

class CubePrefill {
    TPipe pipe;
    TBuf<TPosition::A1> queryBuffer, probabilityBuffer;
    TBuf<TPosition::B1> keyBuffer, valueBuffer;
    TBuf<TPosition::A2> leftBuffer;
    TBuf<TPosition::B2> rightBuffer;
    TBuf<TPosition::CO1> resultBuffer;
    GlobalTensor<BF> queryGM, keyGM, valueGM, probabilityGM;
    GlobalTensor<float> scoreGM, productGM;
    LocalTensor<BF> queryL1, keyL1, valueL1, probabilityL1, left, right;
    LocalTensor<float> result;

    __aicore__ inline void loadMatrix(LocalTensor<BF> destination, GlobalTensor<BF> source,
        uint16_t rows, uint32_t width, uint64_t stride) {
        Nd2NzParams params{1, rows, width, 0, stride, Tile, 1, 0};
        DataCopy(destination, source, params);
    }

    __aicore__ inline void multiply(LocalTensor<BF> lhs, LocalTensor<BF> rhs,
        uint16_t depth, uint16_t columns, bool transposeB, bool initialize) {
        LoadData2DParamsV2 leftParams{0, 0, 4, uint16_t(depth / 16), 4, uint16_t(depth / 16), false, 0};
        LoadData2DParamsV2 rightParams{0, 0, uint16_t((transposeB ? depth : columns) / 16),
            uint16_t((transposeB ? columns : depth) / 16), 4, uint16_t(columns / 16), transposeB, 0};
        LoadData(left, lhs, leftParams);
        LoadData(right, rhs, rightParams);
        synchronize<HardEvent::MTE1_M>();
        MmadParams params{Tile, columns, depth, 0, false, initialize};
        Mmad(result, left, right, params);
        synchronize<HardEvent::M_MTE1>();
    }

    __aicore__ inline void storeMatrix(GlobalTensor<float> destination, uint16_t columns, uint32_t stride) {
        synchronize<HardEvent::M_FIX>();
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> params{columns, Tile, Tile, stride};
        Fixpipe<float, float, CFG_ROW_MAJOR>(destination, result, params);
        synchronize<HardEvent::FIX_M>();
    }

public:
    __aicore__ inline void run(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR workspace,
        const PrefillShape& shape) {
        const int64_t core = GetBlockIdx();
        auto exchange = reinterpret_cast<__gm__ float*>(workspace) + core * WorkspaceFloats;
        queryGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(query));
        keyGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(key));
        valueGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(value));
        scoreGM.SetGlobalBuffer(exchange + ScoreOffset);
        probabilityGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(exchange + ProbabilityOffset));
        productGM.SetGlobalBuffer(exchange + ProductOffset);
        pipe.InitBuffer(queryBuffer, Tile * MaxWidth * sizeof(BF));
        pipe.InitBuffer(keyBuffer, Tile * MaxWidth * sizeof(BF));
        pipe.InitBuffer(valueBuffer, Tile * MaxWidth * sizeof(BF));
        pipe.InitBuffer(probabilityBuffer, TileArea * sizeof(BF));
        pipe.InitBuffer(leftBuffer, TileArea * sizeof(BF));
        pipe.InitBuffer(rightBuffer, TileArea * sizeof(BF));
        pipe.InitBuffer(resultBuffer, TileArea * sizeof(float));
        queryL1 = queryBuffer.Get<BF>();
        keyL1 = keyBuffer.Get<BF>();
        valueL1 = valueBuffer.Get<BF>();
        probabilityL1 = probabilityBuffer.Get<BF>();
        left = leftBuffer.Get<BF>();
        right = rightBuffer.Get<BF>();
        result = resultBuffer.Get<float>();
        const int64_t queryTiles = (shape.rows + Tile - 1) / Tile;
        const int64_t tasks = shape.batches * shape.heads * queryTiles;
        for (int64_t task = core; task < tasks; task += shape.blocks) {
            const int64_t batch = task / queryTiles / shape.heads;
            const int64_t head = task / queryTiles % shape.heads;
            const int64_t firstRow = task % queryTiles * Tile;
            const uint16_t rowCount = shape.rows - firstRow < Tile ? shape.rows - firstRow : Tile;
            const int64_t queryBase = batch * shape.queryBatch + head * shape.queryHead + firstRow * shape.queryRow;
            const int64_t keyBase = batch * shape.keyBatch + head * shape.keyHead;
            const int64_t valueBase = batch * shape.valueBatch + head * shape.valueHead;
            loadMatrix(queryL1, queryGM[queryBase], rowCount, shape.width, shape.queryRow);
            for (int64_t start = 0; start < shape.keys; start += Tile) {
                const uint16_t count = shape.keys - start < Tile ? shape.keys - start : Tile;
                loadMatrix(keyL1, keyGM[keyBase + start * shape.width], count, shape.width, shape.width);
                synchronize<HardEvent::MTE2_MTE1>();
                loadMatrix(valueL1, valueGM[valueBase + start * shape.width], count, shape.width, shape.width);
                for (int32_t feature = 0; feature < shape.width; feature += Tile) {
                    const uint16_t depth = shape.width - feature < Tile ? shape.width - feature : Tile;
                    multiply(queryL1[feature * Tile], keyL1[feature * Tile], depth, Tile, false, feature == 0);
                }
                storeMatrix(scoreGM, Tile, Tile);
                notifyVectors<PIPE_FIX>(ScoreReady);
                awaitVectors(ProbabilityReady);
                loadMatrix(probabilityL1, probabilityGM, Tile, Tile, Tile);
                synchronize<HardEvent::MTE2_MTE1>();
                for (int32_t feature = 0; feature < shape.width; feature += Tile) {
                    const uint16_t columns = shape.width - feature < Tile ? shape.width - feature : Tile;
                    multiply(probabilityL1, valueL1[feature * Tile], Tile, columns, true, true);
                    storeMatrix(productGM[feature], columns, shape.width);
                }
                notifyVectors<PIPE_FIX>(ProductReady);
                synchronize<HardEvent::MTE1_MTE2>();
                awaitVectors(ProductConsumed);
            }
        }
    }
};

__aicore__ inline void onlineSoftmax(LocalTensor<float> scores, LocalTensor<float> allowed,
    LocalTensor<float> maxima, LocalTensor<float> sums, LocalTensor<float> factors,
    uint16_t rowCount, uint32_t keyCount, float scale) {
    auto scorePtr = reinterpret_cast<__ubuf__ float*>(scores.GetPhyAddr());
    auto maskPtr = reinterpret_cast<__ubuf__ float*>(allowed.GetPhyAddr());
    auto maxPtr = reinterpret_cast<__ubuf__ float*>(maxima.GetPhyAddr());
    auto sumPtr = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto factorPtr = reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr());
    __VEC_SCOPE__ {
        Reg::RegTensor<float> logits, maskValues, oldMax, oldSum, tileMax, newMax;
        Reg::RegTensor<float> minimum, zero, shifted, weights, delta, factor, tileSum, updatedSum;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::MaskReg active = Reg::UpdateMask<float>(keyCount);
        Reg::MaskReg permitted;
        Reg::Duplicate(minimum, -3.402823466e38f);
        Reg::Duplicate(zero, 0.0f);
        for (uint16_t row = 0; row < rowCount; ++row) {
            Reg::LoadAlign(logits, scorePtr + row * Tile);
            Reg::LoadAlign(maskValues, maskPtr + row * Tile);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(oldMax, maxPtr + row);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(oldSum, sumPtr + row);
            Reg::Compares<float, CMPMODE::GT>(permitted, maskValues, 0.0f, active);
            Reg::Muls(logits, logits, scale, full);
            Reg::Select(logits, logits, minimum, permitted);
            Reg::Reduce<ReduceType::MAX>(tileMax, logits, full);
            Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(newMax, tileMax, full);
            Reg::Max(newMax, newMax, oldMax, full);
            Reg::Sub(delta, oldMax, newMax, full);
            Reg::Exp(factor, delta, full);
            Reg::Sub(shifted, logits, newMax, full);
            Reg::Exp(weights, shifted, full);
            Reg::Select(weights, weights, zero, permitted);
            Reg::Reduce<ReduceType::SUM>(tileSum, weights, full);
            Reg::Mul(updatedSum, oldSum, factor, full);
            Reg::Add(updatedSum, updatedSum, tileSum, full);
            Reg::StoreAlign(scorePtr + row * Tile, weights, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(maxPtr + row, newMax, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(sumPtr + row, updatedSum, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(factorPtr + row, factor, full);
        }
    }
}

template <bool finalTile>
__aicore__ inline void updateNumerator(LocalTensor<float> numerator, LocalTensor<float> product,
    LocalTensor<float> factors, LocalTensor<float> sums, uint16_t rowCount, uint32_t width) {
    auto accPtr = reinterpret_cast<__ubuf__ float*>(numerator.GetPhyAddr());
    auto productPtr = reinterpret_cast<__ubuf__ float*>(product.GetPhyAddr());
    auto factorPtr = reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr());
    auto sumPtr = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    uint16_t panels = (width + Tile - 1) / Tile;
    __VEC_SCOPE__ {
        Reg::RegTensor<float> accumulator, contribution, rescale, denominator, one;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::Duplicate(one, 1.0f);
        for (uint16_t row = 0; row < rowCount; ++row) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rescale, factorPtr + row);
            if constexpr (finalTile) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(denominator, sumPtr + row);
                Reg::Max(denominator, denominator, one, full);
            }
            uint32_t remaining = width;
            for (uint16_t panel = 0; panel < panels; ++panel) {
                Reg::MaskReg active = Reg::UpdateMask<float>(remaining);
                uint32_t offset = row * width + panel * Tile;
                Reg::LoadAlign(accumulator, accPtr + offset);
                Reg::LoadAlign(contribution, productPtr + offset);
                Reg::Mul(accumulator, accumulator, rescale, active);
                Reg::Add(accumulator, accumulator, contribution, active);
                if constexpr (finalTile) Reg::Div(accumulator, accumulator, denominator, active);
                Reg::StoreAlign(accPtr + offset, accumulator, active);
            }
        }
    }
}

class VectorPrefill {
    TPipe pipe;
    TBuf<TPosition::VECIN> scoreBuffer, maskBuffer, productBuffer;
    TBuf<TPosition::VECCALC> stateBuffer, maskHalfBuffer, maskFloatBuffer;
    TBuf<TPosition::VECOUT> probabilityBuffer, outputBuffer;
    GlobalTensor<float> scoreGM, productGM;
    GlobalTensor<uint8_t> maskGM;
    GlobalTensor<BF> probabilityGM, outputGM;

public:
    __aicore__ inline void run(GM_ADDR mask, GM_ADDR output, GM_ADDR workspace, const PrefillShape& shape) {
        const int64_t core = GetBlockIdx() / GetSubBlockNum();
        const int32_t rowOffset = GetSubBlockIdx() * HalfRows;
        const int32_t width = shape.width;
        auto exchange = reinterpret_cast<__gm__ float*>(workspace) + core * WorkspaceFloats;
        scoreGM.SetGlobalBuffer(exchange + ScoreOffset + rowOffset * Tile);
        productGM.SetGlobalBuffer(exchange + ProductOffset + rowOffset * width);
        probabilityGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(exchange + ProbabilityOffset) + rowOffset * Tile);
        maskGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask));
        outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(output));
        constexpr int Elements = HalfRows * Tile;
        constexpr int Capacity = HalfRows * MaxWidth;
        pipe.InitBuffer(scoreBuffer, Elements * sizeof(float));
        pipe.InitBuffer(maskBuffer, Elements);
        pipe.InitBuffer(maskHalfBuffer, Elements * sizeof(half));
        pipe.InitBuffer(maskFloatBuffer, Elements * sizeof(float));
        pipe.InitBuffer(productBuffer, (Capacity + Tile) * sizeof(float));
        pipe.InitBuffer(stateBuffer, (Capacity + Tile + 3 * HalfRows) * sizeof(float));
        pipe.InitBuffer(probabilityBuffer, Elements * sizeof(BF));
        pipe.InitBuffer(outputBuffer, Capacity * sizeof(BF));
        auto scores = scoreBuffer.Get<float>();
        auto maskBytes = maskBuffer.Get<uint8_t>();
        auto maskHalf = maskHalfBuffer.Get<half>();
        auto maskFloat = maskFloatBuffer.Get<float>();
        auto product = productBuffer.Get<float>();
        auto numerator = stateBuffer.Get<float>();
        auto maxima = numerator[Capacity + Tile];
        auto sums = maxima[HalfRows];
        auto factors = sums[HalfRows];
        auto probabilities = probabilityBuffer.Get<BF>();
        auto result = outputBuffer.Get<BF>();
        const int64_t queryTiles = (shape.rows + Tile - 1) / Tile;
        const int64_t tasks = shape.batches * shape.heads * queryTiles;
        for (int64_t task = core; task < tasks; task += shape.blocks) {
            const int64_t batch = task / queryTiles / shape.heads;
            const int64_t head = task / queryTiles % shape.heads;
            const int64_t firstRow = task % queryTiles * Tile + rowOffset;
            const uint16_t rowCount = firstRow >= shape.rows ? 0 :
                (shape.rows - firstRow < HalfRows ? shape.rows - firstRow : HalfRows);
            const int64_t maskBase = batch * shape.maskBatch + head * shape.maskHead + firstRow * shape.maskRow;
            Duplicate(maxima, -3.402823466e38f, HalfRows);
            Duplicate(sums, 0.0f, HalfRows);
            Duplicate(numerator, 0.0f, HalfRows * width);
            for (int64_t start = 0; start < shape.keys; start += Tile) {
                const uint32_t count = shape.keys - start < Tile ? shape.keys - start : Tile;
                if (rowCount) {
                    DataCopyPadExtParams<uint8_t> padding{true, 0, uint8_t((32 - count % 32) % 32), 0};
                    if (shape.maskRow >= count && shape.maskRow - count <= 0xffffffffLL) {
                        DataCopyExtParams params{rowCount, count, uint32_t(shape.maskRow - count),
                            uint32_t(count <= 32 ? 1 : 0), 0};
                        DataCopyPad(maskBytes, maskGM[maskBase + start], params, padding);
                    } else {
                        DataCopyExtParams params{1, count, 0, 0, 0};
                        for (uint16_t row = 0; row < rowCount; ++row) {
                            DataCopyPad(maskBytes[row * Tile], maskGM[maskBase + row * shape.maskRow + start], params, padding);
                        }
                    }
                }
                CrossCoreWaitFlag<4, PIPE_S>(ScoreReady);
                if (rowCount) {
                    DataCopy(scores, scoreGM, rowCount * Tile);
                    synchronize<HardEvent::MTE2_V>();
                    Cast(maskHalf, maskBytes, RoundMode::CAST_NONE, rowCount * Tile);
                    PipeBarrier<PIPE_V>();
                    Cast(maskFloat, maskHalf, RoundMode::CAST_NONE, rowCount * Tile);
                    PipeBarrier<PIPE_V>();
                    onlineSoftmax(scores, maskFloat, maxima, sums, factors, rowCount, count, shape.scale);
                    PipeBarrier<PIPE_V>();
                    Cast(probabilities, scores, RoundMode::CAST_RINT, rowCount * Tile);
                    synchronize<HardEvent::V_MTE3>();
                    DataCopy(probabilityGM, probabilities, rowCount * Tile);
                    synchronize<HardEvent::V_MTE2>();
                }
                CrossCoreSetFlag<4, PIPE_MTE3>(ProbabilityReady);
                CrossCoreWaitFlag<4, PIPE_S>(ProductReady);
                if (rowCount) {
                    DataCopy(product, productGM, rowCount * width);
                    synchronize<HardEvent::MTE2_V>();
                    if (start + Tile >= shape.keys) {
                        updateNumerator<true>(numerator, product, factors, sums, rowCount, width);
                    } else {
                        updateNumerator<false>(numerator, product, factors, sums, rowCount, width);
                    }
                    synchronize<HardEvent::V_MTE2>();
                }
                CrossCoreSetFlag<4, PIPE_MTE2>(ProductConsumed);
            }
            if (rowCount) {
                PipeBarrier<PIPE_V>();
                Cast(result, numerator, RoundMode::CAST_RINT, rowCount * width);
                synchronize<HardEvent::V_MTE3>();
                DataCopy(outputGM[(task / queryTiles * shape.rows + firstRow) * width], result, rowCount * width);
                synchronize<HardEvent::MTE3_V>();
            }
        }
    }
};
}

extern "C" __global__ __aicore__ void attention_prefill(GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR mask, GM_ADDR output, GM_ADDR workspace, int64_t batches, int64_t heads, int64_t rows,
    int64_t keys, int64_t width, int64_t queryBatch, int64_t queryHead, int64_t queryRow,
    int64_t keyBatch, int64_t keyHead, int64_t valueBatch, int64_t valueHead, int64_t maskBatch,
    int64_t maskHead, int64_t maskRow, int64_t blocks, float scale) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    PrefillShape shape{batches, heads, rows, keys, width, queryBatch, queryHead, queryRow,
        keyBatch, keyHead, valueBatch, valueHead, maskBatch, maskHead, maskRow, blocks, scale};
    if ASCEND_IS_AIC {
        CubePrefill cube;
        cube.run(query, key, value, workspace, shape);
    }
    if ASCEND_IS_AIV {
        VectorPrefill vector;
        vector.run(mask, output, workspace, shape);
    }
}
