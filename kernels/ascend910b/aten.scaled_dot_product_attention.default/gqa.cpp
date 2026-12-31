#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t Heads = 16;
constexpr int32_t Keys = 256;
constexpr int32_t Features = 64;
constexpr int32_t MaxWidth = 256;
constexpr int32_t Scores = Heads * Keys;
constexpr int32_t CoreBytes = Scores * 6 + Heads * MaxWidth * 4;
constexpr uint16_t ScoresReady = 0;
constexpr uint16_t WeightsReady = 1;
constexpr uint16_t ProductReady = 2;
constexpr uint16_t ProductConsumed = 3;

struct GqaArgs {
    int64_t groups, kvHeads, keys;
    int32_t ratio, width, splits, blocks;
    float scale;
    int64_t queryBatch, queryHead, keyBatch, keyHead, valueBatch, valueHead;

    __aicore__ inline int64_t Boundary(int32_t part) const {
        if (part == splits) return keys;
        int64_t tiles = 1 + (keys - 1) / Keys;
        return (tiles * part / splits) * Keys;
    }
};

struct Exchange {
    GlobalTensor<float> score, product;
    GlobalTensor<bfloat16_t> weight;

    __aicore__ inline void Init(GM_ADDR workspace, int64_t core) {
        auto base = workspace + core * CoreBytes;
        score.SetGlobalBuffer((__gm__ float *)base);
        weight.SetGlobalBuffer((__gm__ bfloat16_t *)(base + Scores * 4));
        product.SetGlobalBuffer((__gm__ float *)(base + Scores * 6));
    }
};

class GqaCube {
    TBuf<TPosition::A1> queryL1, probabilityL1;
    TBuf<TPosition::B1> keyL1, valueL1;
    TBuf<TPosition::A2> leftL0;
    TBuf<TPosition::B2> rightL0;
    TBuf<TPosition::CO1> resultL0;
    GlobalTensor<bfloat16_t> query, key, value;
    Exchange exchange;

    __aicore__ inline void Stage(LocalTensor<bfloat16_t> destination,
                                 GlobalTensor<bfloat16_t> source, int32_t rows,
                                 int32_t pitch, int32_t width, int64_t stride) {
        Nd2NzParams copy{};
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

    __aicore__ inline void Clear(LocalTensor<uint16_t> destination, int32_t elements) {
        InitConstValueParams<uint16_t> fill{1, static_cast<uint16_t>(elements / 16), 0, 0};
        InitConstValue(destination, fill);
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline void Multiply(int32_t columns, int32_t depth, bool initialize) {
        PipeBarrier<PIPE_ALL>();
        MmadParams params;
        params.m = Heads;
        params.n = columns;
        params.k = depth;
        params.cmatrixInitVal = initialize;
        Mmad(resultL0.Get<float>(), leftL0.Get<bfloat16_t>(), rightL0.Get<bfloat16_t>(), params);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Store(GlobalTensor<float> destination, uint16_t columns, int32_t stride) {
        FixpipeParamsV220 params{columns, Heads, Heads, static_cast<uint32_t>(stride), false};
        Fixpipe<float, float, CFG_ROW_MAJOR>(destination, resultL0.Get<float>(), params);
    }

    __aicore__ inline void QueryKey(int32_t width) {
        LoadData2DParams loadQuery{0, 4, 1, 0, 0, false, 0};
        LoadData2DParams loadKey{0, 64, 1, 0, 0, false, 0};
        for (int32_t feature = 0; feature < width; feature += Features) {
            LoadData(leftL0.Get<bfloat16_t>(), queryL1.Get<bfloat16_t>()[feature * Heads], loadQuery);
            LoadData(rightL0.Get<bfloat16_t>(), keyL1.Get<bfloat16_t>()[feature * Keys], loadKey);
            Multiply(Keys, Features, feature == 0);
        }
        Store(exchange.score, Keys, Keys);
        CrossCoreSetFlag<2, PIPE_FIX>(ScoresReady);
    }

    __aicore__ inline void ProbabilityValue(int32_t width) {
        LoadData2DParams loadWeight{0, 16, 1, 0, 0, false, 0};
        LoadData(leftL0.Get<bfloat16_t>(), probabilityL1.Get<bfloat16_t>(), loadWeight);
        LoadData2DParams loadValue{0, 4, 16, 0, 0, true, 0};
        auto right = rightL0.Get<bfloat16_t>();
        for (int32_t feature = 0; feature < width; feature += Features) {
            auto source = valueL1.Get<bfloat16_t>()[feature * Keys];
            for (int32_t block = 0; block < 16; ++block)
                LoadData(right[block * 1024], source[block * 256], loadValue);
            Multiply(Features, Keys, true);
            Store(exchange.product[feature], Features, width);
            PipeBarrier<PIPE_ALL>();
        }
        CrossCoreSetFlag<2, PIPE_FIX>(ProductReady);
    }

public:
    __aicore__ inline void Run(TPipe &pipe, GM_ADDR queryPtr, GM_ADDR keyPtr, GM_ADDR valuePtr,
                               GM_ADDR workspace, const GqaArgs &args) {
        int64_t core = GetBlockIdx();
        exchange.Init(workspace, core);
        query.SetGlobalBuffer((__gm__ bfloat16_t *)queryPtr);
        key.SetGlobalBuffer((__gm__ bfloat16_t *)keyPtr);
        value.SetGlobalBuffer((__gm__ bfloat16_t *)valuePtr);
        pipe.InitBuffer(queryL1, Heads * MaxWidth * 2);
        pipe.InitBuffer(probabilityL1, Scores * 2);
        pipe.InitBuffer(keyL1, Keys * MaxWidth * 2);
        pipe.InitBuffer(valueL1, Keys * MaxWidth * 2);
        pipe.InitBuffer(leftL0, Heads * Keys * 2);
        pipe.InitBuffer(rightL0, Keys * Features * 2);
        pipe.InitBuffer(resultL0, Scores * 4);
        for (int64_t task = core; task < args.groups * args.splits; task += args.blocks) {
            int64_t group = task / args.splits;
            int64_t batch = group / args.kvHeads;
            int64_t head = group % args.kvHeads;
            int32_t part = task % args.splits;
            int64_t end = args.Boundary(part + 1);
            int64_t queryOffset = batch * args.queryBatch + head * args.ratio * args.queryHead;
            int64_t keyOffset = batch * args.keyBatch + head * args.keyHead;
            int64_t valueOffset = batch * args.valueBatch + head * args.valueHead;
            if (args.ratio < Heads) Clear(queryL1.Get<uint16_t>(), Heads * args.width);
            Stage(queryL1.Get<bfloat16_t>(), query[queryOffset], args.ratio, Heads, args.width, args.queryHead);
            bool productPending = false;
            for (int64_t start = args.Boundary(part); start < end; start += Keys) {
                int32_t count = end - start < Keys ? end - start : Keys;
                Stage(keyL1.Get<bfloat16_t>(), key[keyOffset + start * args.width],
                      count, Keys, args.width, args.width);
                PipeBarrier<PIPE_ALL>();
                QueryKey(args.width);
                if (count < Keys) Clear(valueL1.Get<uint16_t>(), Keys * args.width);
                Stage(valueL1.Get<bfloat16_t>(), value[valueOffset + start * args.width],
                      count, Keys, args.width, args.width);
                if (productPending) CrossCoreWaitFlag(ProductConsumed);
                CrossCoreWaitFlag(WeightsReady);
                Stage(probabilityL1.Get<bfloat16_t>(), exchange.weight, Heads, Heads, Keys, Keys);
                PipeBarrier<PIPE_ALL>();
                ProbabilityValue(args.width);
                productPending = true;
            }
            if (productPending) CrossCoreWaitFlag(ProductConsumed);
        }
    }
};

class GqaVector {
    static constexpr int32_t Rows = Heads / 2;
    static constexpr int32_t Elements = Rows * Keys;
    TBuf<TPosition::VECCALC> scoreBuffer, foldBuffer, stateBuffer, broadcastBuffer;
    TBuf<TPosition::VECCALC> numeratorBuffer, productBuffer, castBuffer, recordBuffer;
    GlobalTensor<bfloat16_t> output;
    GlobalTensor<float> partials;
    Exchange exchange;

    __aicore__ inline void Tail(LocalTensor<float> scores, int32_t count) {
        int32_t aligned = (count + 7) / 8 * 8;
        if (aligned < Keys) {
            for (int32_t row = 0; row < Rows; ++row)
                Duplicate(scores[row * Keys + aligned], -__builtin_inff(), Keys - aligned);
        }
        if (aligned != count) {
            PipeBarrier<PIPE_ALL>();
            for (int32_t row = 0; row < Rows; ++row)
                for (int32_t column = count; column < aligned; ++column)
                    scores.SetValue(row * Keys + column, -__builtin_inff());
            PipeBarrier<PIPE_ALL>();
        }
    }

    template<bool FindMax>
    __aicore__ inline void ReduceRows(LocalTensor<float> result, LocalTensor<float> scores) {
        auto fold = foldBuffer.Get<float>();
        BinaryRepeatParams first{1, 1, 1, 8, 32, 32};
        if constexpr (FindMax) {
            Max(fold, scores, scores[64], 64, Rows, first);
            Max(fold[Rows * 64], scores[128], scores[192], 64, Rows, first);
            PipeBarrier<PIPE_V>();
            Max(fold, fold, fold[Rows * 64], Rows * 64);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(result, fold, 64, Rows, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            Add(fold, scores, scores[64], 64, Rows, first);
            Add(fold[Rows * 64], scores[128], scores[192], 64, Rows, first);
            PipeBarrier<PIPE_V>();
            Add(fold, fold, fold[Rows * 64], Rows * 64);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(result, fold, 64, Rows, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Softmax(int32_t lane, int32_t count, const GqaArgs &args) {
        auto scores = scoreBuffer.Get<float>();
        auto maximum = stateBuffer.Get<float>();
        auto mass = maximum[8];
        auto next = maximum[16];
        auto factor = maximum[24];
        auto total = maximum[32];
        auto expanded = broadcastBuffer.Get<float>();
        auto numerator = numeratorBuffer.Get<float>();
        auto weights = castBuffer.Get<bfloat16_t>();
        PipeBarrier<PIPE_ALL>();
        Muls(scores, scores, args.scale, Elements);
        PipeBarrier<PIPE_V>();
        if (count < Keys) Tail(scores, count);
        PipeBarrier<PIPE_V>();
        ReduceRows<true>(next, scores);
        Max(next, maximum, next, Rows);
        PipeBarrier<PIPE_V>();
        Sub(factor, maximum, next, Rows);
        Brcb(expanded, next, 1, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        Exp(factor, factor, Rows);
        for (int32_t column = 0; column < Keys; column += 64)
            Sub(scores[column], scores[column], expanded, 64, Rows,
                BinaryRepeatParams{1, 1, 0, 32, 32, 1});
        Adds(maximum, next, 0.0f, Rows);
        PipeBarrier<PIPE_V>();
        Exp(scores, scores, Elements);
        Mul(mass, mass, factor, Rows);
        Brcb(expanded, factor, 1, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        Cast(weights, scores, RoundMode::CAST_RINT, Elements);
        PipeBarrier<PIPE_ALL>();
        DataCopy(exchange.weight[lane * Elements], weights, Elements);
        CrossCoreSetFlag<2, PIPE_MTE3>(WeightsReady);
        ReduceRows<false>(total, scores);
        Add(mass, mass, total, Rows);
        uint8_t stride = args.width / 8;
        for (int32_t feature = 0; feature < args.width; feature += Features)
            Mul(numerator[feature], numerator[feature], expanded, 64, Rows,
                BinaryRepeatParams{1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Finish(int64_t first, int32_t rows, int32_t part, const GqaArgs &args) {
        if (rows <= 0) return;
        auto maximum = stateBuffer.Get<float>();
        auto mass = maximum[8];
        auto numerator = numeratorBuffer.Get<float>();
        if (args.splits == 1) {
            auto expanded = broadcastBuffer.Get<float>();
            auto converted = castBuffer.Get<bfloat16_t>();
            Brcb(expanded, mass, 1, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            uint8_t stride = args.width / 8;
            for (int32_t feature = 0; feature < args.width; feature += Features)
                Div(numerator[feature], numerator[feature], expanded, 64, Rows,
                    BinaryRepeatParams{1, 1, 0, stride, stride, 1});
            PipeBarrier<PIPE_V>();
            Cast(converted, numerator, RoundMode::CAST_RINT, rows * args.width);
            PipeBarrier<PIPE_ALL>();
            DataCopy(output[first * args.width], converted, rows * args.width);
        } else {
            auto records = recordBuffer.Get<float>();
            int32_t pitch = args.width + 8;
            Duplicate(records, 0.0f, rows * pitch);
            PipeBarrier<PIPE_V>();
            for (int32_t row = 0; row < rows; ++row)
                Adds(records[row * pitch + 8], numerator[row * args.width], 0.0f, args.width);
            PipeBarrier<PIPE_ALL>();
            for (int32_t row = 0; row < rows; ++row) {
                records.SetValue(row * pitch, maximum.GetValue(row));
                records.SetValue(row * pitch + 1, mass.GetValue(row));
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyParams copy{static_cast<uint16_t>(rows), static_cast<uint16_t>(pitch / 8),
                                0, static_cast<uint16_t>((args.splits - 1) * pitch / 8)};
            DataCopy(partials[(first * args.splits + part) * pitch], records, copy);
        }
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void Run(TPipe &pipe, GM_ADDR outputPtr, GM_ADDR partialPtr,
                               GM_ADDR workspace, const GqaArgs &args) {
        int64_t core = GetBlockIdx() / 2;
        int32_t lane = GetSubBlockIdx();
        exchange.Init(workspace, core);
        output.SetGlobalBuffer((__gm__ bfloat16_t *)outputPtr);
        if (args.splits > 1) partials.SetGlobalBuffer((__gm__ float *)partialPtr);
        pipe.InitBuffer(scoreBuffer, Elements * 4);
        pipe.InitBuffer(foldBuffer, Rows * 128 * 4);
        pipe.InitBuffer(stateBuffer, 40 * 4);
        pipe.InitBuffer(broadcastBuffer, Rows * 32);
        pipe.InitBuffer(numeratorBuffer, Rows * MaxWidth * 4);
        pipe.InitBuffer(productBuffer, Rows * MaxWidth * 4);
        pipe.InitBuffer(castBuffer, Elements * 2);
        pipe.InitBuffer(recordBuffer, Rows * (MaxWidth + 8) * 4);
        auto numerator = numeratorBuffer.Get<float>();
        auto product = productBuffer.Get<float>();
        int32_t size = Rows * args.width;
        for (int64_t task = core; task < args.groups * args.splits; task += args.blocks) {
            int64_t group = task / args.splits;
            int32_t part = task % args.splits;
            int64_t end = args.Boundary(part + 1);
            int32_t rows = args.ratio - lane * Rows;
            if (rows > Rows) rows = Rows;
            Duplicate(numerator, 0.0f, size);
            Duplicate(stateBuffer.Get<float>(), -3.402823466e38f, Rows);
            Duplicate(stateBuffer.Get<float>()[8], 0.0f, Rows);
            for (int64_t start = args.Boundary(part); start < end; start += Keys) {
                int32_t count = end - start < Keys ? end - start : Keys;
                CrossCoreWaitFlag(ScoresReady);
                DataCopy(scoreBuffer.Get<float>(), exchange.score[lane * Elements], Elements);
                Softmax(lane, count, args);
                CrossCoreWaitFlag(ProductReady);
                DataCopy(product, exchange.product[lane * size], size);
                PipeBarrier<PIPE_ALL>();
                CrossCoreSetFlag<2, PIPE_MTE3>(ProductConsumed);
                Add(numerator, numerator, product, size);
                PipeBarrier<PIPE_V>();
            }
            Finish(group * args.ratio + lane * Rows, rows, part, args);
        }
    }
};
}

extern "C" __global__ __aicore__ void attention_gqa(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR output, GM_ADDR partials, GM_ADDR workspace,
    int64_t groups, int64_t kvHeads, int64_t keys, int32_t ratio, int32_t width, int32_t splits,
    int32_t blocks, float scale, int64_t queryBatch, int64_t queryHead, int64_t keyBatch,
    int64_t keyHead, int64_t valueBatch, int64_t valueHead) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GqaArgs args{groups, kvHeads, keys, ratio, width, splits, blocks, scale,
                 queryBatch, queryHead, keyBatch, keyHead, valueBatch, valueHead};
    TPipe pipe;
    if ASCEND_IS_AIC {
        GqaCube cube;
        cube.Run(pipe, query, key, value, workspace, args);
    }
    if ASCEND_IS_AIV {
        GqaVector vectorKernel;
        vectorKernel.Run(pipe, output, partials, workspace, args);
    }
}
