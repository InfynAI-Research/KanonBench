#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t QueryTile = 32;
constexpr int32_t KeyTile = 64;
constexpr int32_t FeatureTile = 64;
constexpr int32_t ScoreCount = QueryTile * KeyTile;
constexpr int32_t MaxWidth = 256;
constexpr int32_t CoreBytes = ScoreCount * 6 + QueryTile * MaxWidth * 4;
constexpr uint16_t ScoresReady = 0;
constexpr uint16_t WeightsReady = 1;
constexpr uint16_t ProductReady = 2;
constexpr uint16_t ProductConsumed = 3;

struct PrefillLayout {
    int64_t batch, head, row;

    __aicore__ inline int64_t Offset(int64_t batchId, int64_t headId, int64_t rowId) const {
        return batchId * batch + headId * head + rowId * row;
    }
};

struct PrefillArgs {
    int64_t batches, heads, queries, keys;
    int32_t width, blocks;
    float scale;
    PrefillLayout query, key, value, mask;
    int64_t maskKey;
};

struct TileExchange {
    GlobalTensor<float> scores, product;
    GlobalTensor<bfloat16_t> weights;

    __aicore__ inline void Init(GM_ADDR workspace, int64_t core) {
        auto base = workspace + core * CoreBytes;
        scores.SetGlobalBuffer((__gm__ float *)base);
        weights.SetGlobalBuffer((__gm__ bfloat16_t *)(base + ScoreCount * 4));
        product.SetGlobalBuffer((__gm__ float *)(base + ScoreCount * 6));
    }
};

class PrefillCube {
    TBuf<TPosition::A1> queryL1, probabilityL1;
    TBuf<TPosition::B1> keyL1, valueL1;
    TBuf<TPosition::A2> leftL0;
    TBuf<TPosition::B2> rightL0;
    TBuf<TPosition::CO1> resultL0;
    GlobalTensor<bfloat16_t> query, key, value;
    TileExchange exchange;

    __aicore__ inline void Stage(LocalTensor<bfloat16_t> destination,
                                 GlobalTensor<bfloat16_t> source, int32_t rows,
                                 int32_t pitch, int32_t width, int64_t stride) {
        Nd2NzParams copy;
        copy.ndNum = 1;
        copy.dValue = width;
        copy.dstNzC0Stride = pitch;
        copy.dstNzNStride = 1;
        if (stride >= width && stride <= 65535) {
            copy.nValue = rows;
            copy.srcDValue = stride;
            DataCopy(destination, source, copy);
        } else {
            copy.nValue = 1;
            copy.srcDValue = width;
            for (int32_t row = 0; row < rows; ++row)
                DataCopy(destination[row * 16], source[row * stride], copy);
        }
    }

    __aicore__ inline void LoadLeft(LocalTensor<bfloat16_t> source) {
        auto left = leftL0.Get<bfloat16_t>();
        LoadData2DParams load{0, 4, 2, 0, 0, false, 0};
        for (int32_t block = 0; block < 2; ++block)
            LoadData(left[block * 1024], source[block * 256], load);
    }

    __aicore__ inline void LoadKey(LocalTensor<bfloat16_t> source) {
        LoadData2DParams load{0, 16, 1, 0, 0, false, 0};
        LoadData(rightL0.Get<bfloat16_t>(), source, load);
    }

    __aicore__ inline void LoadValue(LocalTensor<bfloat16_t> source) {
        auto right = rightL0.Get<bfloat16_t>();
        LoadData2DParams load{0, 4, 4, 0, 0, true, 0};
        for (int32_t block = 0; block < 4; ++block)
            LoadData(right[block * 1024], source[block * 256], load);
    }

    __aicore__ inline void Multiply(bool initialize, int32_t depth) {
        PipeBarrier<PIPE_ALL>();
        MmadParams params;
        params.m = QueryTile;
        params.n = KeyTile;
        params.k = depth;
        params.cmatrixInitVal = initialize;
        Mmad(resultL0.Get<float>(), leftL0.Get<bfloat16_t>(), rightL0.Get<bfloat16_t>(), params);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Store(GlobalTensor<float> destination, int32_t stride) {
        FixpipeParamsV220 params{KeyTile, QueryTile, QueryTile, static_cast<uint32_t>(stride), false};
        Fixpipe<float, float, CFG_ROW_MAJOR>(destination, resultL0.Get<float>(), params);
    }

public:
    __aicore__ inline void Run(TPipe &pipe, GM_ADDR queryPtr, GM_ADDR keyPtr, GM_ADDR valuePtr,
                               GM_ADDR workspace, const PrefillArgs &args) {
        int64_t core = GetBlockIdx();
        exchange.Init(workspace, core);
        query.SetGlobalBuffer((__gm__ bfloat16_t *)queryPtr);
        key.SetGlobalBuffer((__gm__ bfloat16_t *)keyPtr);
        value.SetGlobalBuffer((__gm__ bfloat16_t *)valuePtr);
        pipe.InitBuffer(queryL1, QueryTile * MaxWidth * 2);
        pipe.InitBuffer(probabilityL1, ScoreCount * 2);
        pipe.InitBuffer(keyL1, KeyTile * MaxWidth * 2);
        pipe.InitBuffer(valueL1, KeyTile * MaxWidth * 2);
        pipe.InitBuffer(leftL0, QueryTile * FeatureTile * 2);
        pipe.InitBuffer(rightL0, KeyTile * FeatureTile * 2);
        pipe.InitBuffer(resultL0, ScoreCount * 4);
        int64_t groups = (args.queries + QueryTile - 1) / QueryTile;
        int64_t tasks = args.batches * args.heads * groups;
        for (int64_t task = core; task < tasks; task += args.blocks) {
            int64_t batch = task / groups / args.heads;
            int64_t head = task / groups % args.heads;
            int64_t first = task % groups * QueryTile;
            int32_t rows = args.queries - first < QueryTile ? args.queries - first : QueryTile;
            Stage(queryL1.Get<bfloat16_t>(), query[args.query.Offset(batch, head, first)],
                  rows, QueryTile, args.width, args.query.row);
            for (int64_t start = 0; start < args.keys; start += KeyTile) {
                int32_t count = args.keys - start < KeyTile ? args.keys - start : KeyTile;
                Stage(keyL1.Get<bfloat16_t>(), key[args.key.Offset(batch, head, start)],
                      count, KeyTile, args.width, args.width);
                PipeBarrier<PIPE_ALL>();
                for (int32_t feature = 0; feature < args.width; feature += FeatureTile) {
                    LoadLeft(queryL1.Get<bfloat16_t>()[feature * QueryTile]);
                    LoadKey(keyL1.Get<bfloat16_t>()[feature * KeyTile]);
                    Multiply(feature == 0, FeatureTile);
                }
                Store(exchange.scores, KeyTile);
                CrossCoreSetFlag<2, PIPE_FIX>(ScoresReady);
                if (count < KeyTile) {
                    InitConstValueParams<uint16_t> clear{1,
                        static_cast<uint16_t>(KeyTile * args.width / 16), 0, 0};
                    InitConstValue(valueL1.Get<uint16_t>(), clear);
                    PipeBarrier<PIPE_MTE2>();
                }
                Stage(valueL1.Get<bfloat16_t>(), value[args.value.Offset(batch, head, start)],
                      count, KeyTile, args.width, args.width);
                CrossCoreWaitFlag(WeightsReady);
                Stage(probabilityL1.Get<bfloat16_t>(), exchange.weights, QueryTile,
                      QueryTile, KeyTile, KeyTile);
                PipeBarrier<PIPE_ALL>();
                LoadLeft(probabilityL1.Get<bfloat16_t>());
                for (int32_t feature = 0; feature < args.width; feature += FeatureTile) {
                    LoadValue(valueL1.Get<bfloat16_t>()[feature * KeyTile]);
                    Multiply(true, KeyTile);
                    Store(exchange.product[feature], args.width);
                    PipeBarrier<PIPE_ALL>();
                }
                CrossCoreSetFlag<2, PIPE_FIX>(ProductReady);
                CrossCoreWaitFlag(ProductConsumed);
            }
        }
    }
};

class PrefillVector {
    static constexpr int32_t Rows = QueryTile / 2;
    static constexpr int32_t Elements = Rows * KeyTile;
    TBuf<TPosition::VECCALC> scoreBuffer, maskBuffer, halfBuffer, selectBuffer;
    TBuf<TPosition::VECCALC> stateBuffer, broadcastBuffer, numeratorBuffer, productBuffer, castBuffer;
    GlobalTensor<uint8_t> mask;
    GlobalTensor<bfloat16_t> output;
    TileExchange exchange;

    __aicore__ inline void ReadMask(int64_t offset, int32_t rows, int32_t count,
                                    const PrefillArgs &args) {
        auto flags = maskBuffer.Get<uint8_t>();
        if (rows != Rows || count != KeyTile || !args.maskKey) {
            Duplicate(maskBuffer.Get<uint16_t>(), static_cast<uint16_t>(0), Elements / 2);
            PipeBarrier<PIPE_ALL>();
        }
        if (!rows) return;
        if (!args.maskKey) {
            for (int32_t row = 0; row < rows; ++row) {
                if (mask.GetValue(offset + row * args.mask.row)) {
                    Duplicate(maskBuffer.Get<uint16_t>()[row * 32], static_cast<uint16_t>(0x0101), count / 2 + count % 2);
                }
            }
            PipeBarrier<PIPE_ALL>();
            if (count % 2) {
                for (int32_t row = 0; row < rows; ++row)
                    flags.SetValue(row * KeyTile + count, 0);
            }
            return;
        }
        DataCopyPadExtParams<uint8_t> pad{true, 0, static_cast<uint8_t>((32 - count % 32) % 32), 0};
        DataCopyExtParams copy{1, static_cast<uint32_t>(count), 0, static_cast<uint32_t>(count <= 32), 0};
        if (args.mask.row >= count && args.mask.row - count <= 0xffffffffLL) {
            copy.blockCount = rows;
            copy.srcStride = args.mask.row - count;
            DataCopyPad(flags, mask[offset], copy, pad);
        } else {
            for (int32_t row = 0; row < rows; ++row)
                DataCopyPad(flags[row * KeyTile], mask[offset + row * args.mask.row], copy, pad);
        }
    }

    __aicore__ inline void Softmax(int32_t lane, float scale, int32_t width) {
        auto scores = scoreBuffer.Get<float>();
        auto flags = maskBuffer.Get<uint8_t>();
        auto converted = halfBuffer.Get<half>();
        auto keep = selectBuffer.Get<uint8_t>();
        auto maximum = stateBuffer.Get<float>();
        auto mass = maximum[16];
        auto next = maximum[32];
        auto factor = maximum[48];
        auto total = maximum[64];
        auto expanded = broadcastBuffer.Get<float>();
        auto numerator = numeratorBuffer.Get<float>();
        auto weights = castBuffer.Get<bfloat16_t>();
        PipeBarrier<PIPE_ALL>();
        Cast(converted, flags, RoundMode::CAST_NONE, Elements);
        Muls(scores, scores, scale, Elements);
        PipeBarrier<PIPE_V>();
        CompareScalar(keep, converted, static_cast<half>(0), CMPMODE::NE, Elements);
        PipeBarrier<PIPE_V>();
        Select(scores, keep, scores, -__builtin_inff(), SELMODE::VSEL_TENSOR_SCALAR_MODE, Elements);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(next, scores, 64, Rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(next, maximum, next, Rows);
        PipeBarrier<PIPE_V>();
        Sub(factor, maximum, next, Rows);
        Brcb(expanded, next, 2, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        Exp(factor, factor, Rows);
        Sub(scores, scores, expanded, 64, Rows, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
        Adds(maximum, next, 0.0f, Rows);
        PipeBarrier<PIPE_V>();
        Exp(scores, scores, Elements);
        Mul(mass, mass, factor, Rows);
        Brcb(expanded, factor, 2, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        Cast(weights, scores, RoundMode::CAST_RINT, Elements);
        WholeReduceSum(total, scores, 64, Rows, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        DataCopy(exchange.weights[lane * Elements], weights, Elements);
        CrossCoreSetFlag<2, PIPE_MTE3>(WeightsReady);
        Add(mass, mass, total, Rows);
        uint8_t stride = width / 8;
        for (int32_t feature = 0; feature < width; feature += FeatureTile)
            Mul(numerator[feature], numerator[feature], expanded, 64, Rows,
                BinaryRepeatParams{1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Finish(int64_t offset, int32_t rows, int32_t width) {
        if (!rows) return;
        auto mass = stateBuffer.Get<float>()[16];
        auto expanded = broadcastBuffer.Get<float>();
        auto numerator = numeratorBuffer.Get<float>();
        auto result = castBuffer.Get<bfloat16_t>();
        Maxs(mass, mass, 1.0f, Rows);
        PipeBarrier<PIPE_V>();
        Brcb(expanded, mass, 2, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        uint8_t stride = width / 8;
        for (int32_t feature = 0; feature < width; feature += FeatureTile)
            Div(numerator[feature], numerator[feature], expanded, 64, Rows,
                BinaryRepeatParams{1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        Cast(result, numerator, RoundMode::CAST_RINT, rows * width);
        PipeBarrier<PIPE_ALL>();
        DataCopy(output[offset], result, rows * width);
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void Run(TPipe &pipe, GM_ADDR maskPtr, GM_ADDR outputPtr,
                               GM_ADDR workspace, const PrefillArgs &args) {
        int64_t core = GetBlockIdx() / 2;
        int32_t lane = GetSubBlockIdx();
        exchange.Init(workspace, core);
        mask.SetGlobalBuffer((__gm__ uint8_t *)maskPtr);
        output.SetGlobalBuffer((__gm__ bfloat16_t *)outputPtr);
        pipe.InitBuffer(scoreBuffer, Elements * 4);
        pipe.InitBuffer(maskBuffer, Elements);
        pipe.InitBuffer(halfBuffer, Elements * 2);
        pipe.InitBuffer(selectBuffer, Elements / 8);
        pipe.InitBuffer(stateBuffer, 80 * 4);
        pipe.InitBuffer(broadcastBuffer, Rows * 32);
        pipe.InitBuffer(numeratorBuffer, Rows * MaxWidth * 4);
        pipe.InitBuffer(productBuffer, Rows * MaxWidth * 4);
        pipe.InitBuffer(castBuffer, Rows * MaxWidth * 2);
        int64_t groups = (args.queries + QueryTile - 1) / QueryTile;
        int64_t tasks = args.batches * args.heads * groups;
        int32_t size = Rows * args.width;
        auto numerator = numeratorBuffer.Get<float>();
        auto product = productBuffer.Get<float>();
        for (int64_t task = core; task < tasks; task += args.blocks) {
            int64_t batch = task / groups / args.heads;
            int64_t head = task / groups % args.heads;
            int64_t first = task % groups * QueryTile + lane * Rows;
            int32_t rows = first >= args.queries ? 0 :
                (args.queries - first < Rows ? args.queries - first : Rows);
            Duplicate(numerator, 0.0f, size);
            Duplicate(stateBuffer.Get<float>(), -3.402823466e38f, Rows);
            Duplicate(stateBuffer.Get<float>()[16], 0.0f, Rows);
            for (int64_t start = 0; start < args.keys; start += KeyTile) {
                int32_t count = args.keys - start < KeyTile ? args.keys - start : KeyTile;
                ReadMask(args.mask.Offset(batch, head, first) + start * args.maskKey, rows, count, args);
                CrossCoreWaitFlag(ScoresReady);
                DataCopy(scoreBuffer.Get<float>(), exchange.scores[lane * Elements], Elements);
                Softmax(lane, args.scale, args.width);
                CrossCoreWaitFlag(ProductReady);
                DataCopy(product, exchange.product[lane * size], size);
                PipeBarrier<PIPE_ALL>();
                CrossCoreSetFlag<2, PIPE_MTE3>(ProductConsumed);
                Add(numerator, numerator, product, size);
                PipeBarrier<PIPE_V>();
            }
            Finish((task / groups * args.queries + first) * args.width, rows, args.width);
        }
    }
};
}

extern "C" __global__ __aicore__ void attention_prefill(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR mask, GM_ADDR output, GM_ADDR workspace,
    int64_t batches, int64_t heads, int64_t queries, int64_t keys, int32_t width, int32_t blocks,
    float scale, int64_t queryBatch, int64_t queryHead, int64_t queryRow,
    int64_t keyBatch, int64_t keyHead, int64_t valueBatch, int64_t valueHead,
    int64_t maskBatch, int64_t maskHead, int64_t maskRow, int64_t maskKey) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    PrefillArgs args{batches, heads, queries, keys, width, blocks, scale,
                     {queryBatch, queryHead, queryRow}, {keyBatch, keyHead, width},
                     {valueBatch, valueHead, width}, {maskBatch, maskHead, maskRow}, maskKey};
    TPipe pipe;
    if ASCEND_IS_AIC {
        PrefillCube cube;
        cube.Run(pipe, query, key, value, workspace, args);
    }
    if ASCEND_IS_AIV {
        PrefillVector vectorKernel;
        vectorKernel.Run(pipe, mask, output, workspace, args);
    }
}
