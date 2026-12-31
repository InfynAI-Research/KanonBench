#include "kernel_operator.h"

using namespace AscendC;

struct AttentionLayout {
    int64_t batch, head, token;
    __aicore__ inline int64_t Offset(int64_t batchId, int64_t headId, int64_t row) const {
        return batchId * batch + headId * head + row * token;
    }
};

struct AttentionArgs {
    int64_t batches, heads, kvHeads, queries, keys;
    int32_t width, tile, splits, subgroup;
    float scale;
    AttentionLayout query, key, value, mask;
    int64_t maskKey;
};

class StreamingAttention {
    TQue<QuePosition::VECIN, 2> keyQueue, valueQueue;
    TQue<QuePosition::VECIN, 1> queryQueue, maskQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<QuePosition::VECCALC> work, resident, sums, stats;
    TBuf<QuePosition::VECCALC> broadcastWeights;
    TBuf<QuePosition::VECCALC> maskValues, maskBits, maskResult;
    GlobalTensor<bfloat16_t> query, key, value, destination;
    GlobalTensor<uint8_t> mask;
    GlobalTensor<float> partials;
    AttentionArgs args;
    bool masked;
    bool vectorMask;
    bool vectorWeights;
    float maximum[4], mass[4];

    __aicore__ inline void LoadRows(LocalTensor<bfloat16_t> local,
                                    GlobalTensor<bfloat16_t> global, int64_t offset,
                                    int64_t stride, int32_t count) {
        const int32_t width = args.width;
        if (stride == width) {
            DataCopy(local, global[offset], count * width);
        } else if (stride >= width && stride % 16 == 0 && (stride - width) / 16 <= 65535) {
            DataCopyParams copy{static_cast<uint16_t>(count), static_cast<uint16_t>(width / 16),
                                static_cast<uint16_t>((stride - width) / 16), 0};
            DataCopy(local, global[offset], copy);
        } else if (stride >= width && stride - width <= 2147483647LL) {
            DataCopyExtParams copy{static_cast<uint16_t>(count), static_cast<uint32_t>(width * 2),
                                   static_cast<uint32_t>((stride - width) * 2), 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
            DataCopyPad(local, global[offset], copy, pad);
        } else {
            for (int32_t row = 0; row < count; ++row)
                DataCopy(local[row * width], global[offset + row * stride], width);
        }
    }

    __aicore__ inline int32_t TileRows(int64_t start) {
        return args.keys - start < args.tile ? static_cast<int32_t>(args.keys - start) : args.tile;
    }

    __aicore__ inline void Prefetch(int64_t keyBase, int64_t valueBase, int64_t start) {
        int32_t count = TileRows(start);
        auto keys = keyQueue.AllocTensor<bfloat16_t>();
        LoadRows(keys, key, keyBase + start * args.key.token, args.key.token, count);
        keyQueue.EnQue(keys);
        auto values = valueQueue.AllocTensor<bfloat16_t>();
        LoadRows(values, value, valueBase + start * args.value.token, args.value.token, count);
        valueQueue.EnQue(values);
    }

    __aicore__ inline void Initialize(int64_t batch, int64_t firstHead, int64_t firstRow,
                                      int32_t members) {
        auto queries = resident.Get<float>();
        auto accum = sums.Get<float>();
        Duplicate(accum, 0.0f, members * args.width);
        for (int32_t member = 0; member < members; ++member) {
            int64_t head = firstHead + (args.queries == 1 ? member : 0);
            int64_t row = firstRow + (args.queries == 1 ? 0 : member);
            auto source = queryQueue.AllocTensor<bfloat16_t>();
            DataCopy(source, query[args.query.Offset(batch, head, row)], args.width);
            queryQueue.EnQue(source);
            auto ready = queryQueue.DeQue<bfloat16_t>();
            Cast(queries[member * args.width], ready, RoundMode::CAST_NONE, args.width);
            queryQueue.FreeTensor(ready);
            maximum[member] = 0.0f;
            mass[member] = 0.0f;
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Scores(LocalTensor<bfloat16_t> keys, int32_t member,
                                  int32_t count, LocalTensor<float> scores) {
        auto data = work.Get<float>();
        auto current = resident.Get<float>()[member * args.width];
        const int32_t width = args.width;
        const uint8_t blocks = static_cast<uint8_t>(width / 8);
        Cast(data, keys, RoundMode::CAST_NONE, count * width);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams product{1, 1, 1, blocks, blocks, 0};
        for (int32_t feature = 0; feature < width; feature += 64) {
            int32_t lanes = width - feature < 64 ? width - feature : 64;
            Mul(data[feature], data[feature], current[feature], lanes,
                static_cast<uint8_t>(count), product);
        }
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams fold{1, 1, 1, blocks, blocks, blocks};
        for (int32_t span = 128; span >= 64; span /= 2) {
            if (width <= span) continue;
            int32_t length = width - span < span ? width - span : span;
            for (int32_t feature = 0; feature < length; feature += 64) {
                int32_t lanes = length - feature < 64 ? length - feature : 64;
                Add(data[feature], data[feature], data[span + feature], lanes,
                    static_cast<uint8_t>(count), fold);
            }
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(scores, data, width < 64 ? width : 64,
                       static_cast<uint8_t>(count), 1, 1, blocks);
        PipeBarrier<PIPE_V>();
        Muls(scores, scores, args.scale, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool ApplyMask(LocalTensor<float> scores, int64_t offset,
                                     int32_t count) {
        if (!masked) return true;
        auto bytes = maskQueue.AllocTensor<uint8_t>();
        uint32_t length = args.maskKey == 0 ? 1 : count;
        DataCopyExtParams copy{1, length, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{vectorMask, 0,
            static_cast<uint8_t>(vectorMask ? (32 - length % 32) % 32 : 0), 0};
        DataCopyPad(bytes, mask[offset], copy, pad);
        maskQueue.EnQue(bytes);
        auto flags = maskQueue.DeQue<uint8_t>();
        if (vectorMask) {
            auto converted = maskValues.Get<half>();
            auto keep = maskBits.Get<uint8_t>();
            auto valid = maskResult.Get<half>();
            const int32_t padded = count <= 32 ? 32 : 64;
            if (padded < args.tile) {
                Duplicate(converted[32], static_cast<half>(0), 32);
                PipeBarrier<PIPE_V>();
            }
            Cast(converted, flags, RoundMode::CAST_NONE, padded);
            maskQueue.FreeTensor(flags);
            PipeBarrier<PIPE_V>();
            CompareScalar(keep, converted, static_cast<half>(0), CMPMODE::NE, 128);
            WholeReduceMax(valid, converted, count, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Select(scores, keep, scores, -__builtin_inff(), SELMODE::VSEL_TENSOR_SCALAR_MODE, args.tile);
            PipeBarrier<PIPE_ALL>();
            return valid.ReinterpretCast<uint16_t>().GetValue(0) != 0;
        }
        PipeBarrier<PIPE_ALL>();
        bool any = false;
        for (int32_t row = 0; row < count; ++row) {
            if (flags.GetValue(args.maskKey == 0 ? 0 : row)) any = true;
            else scores.SetValue(row, -__builtin_inff());
        }
        PipeBarrier<PIPE_ALL>();
        maskQueue.FreeTensor(flags);
        return any;
    }

    __aicore__ inline void Update(LocalTensor<bfloat16_t> values, int32_t member,
                                  int32_t count, LocalTensor<float> scores) {
        auto data = work.Get<float>();
        auto accum = sums.Get<float>()[member * args.width];
        auto weights = scores[72];
        auto reduced = scores[144];
        auto temporary = scores[152];
        ReduceMax(reduced, scores, temporary, count, false);
        PipeBarrier<PIPE_ALL>();
        float next = reduced.GetValue(0);
        if (mass[member] > 0.0f && maximum[member] > next) next = maximum[member];
        scores.SetValue(count, mass[member] > 0.0f ? maximum[member] : next);
        PipeBarrier<PIPE_ALL>();
        Adds(weights, scores, -next, count + 1);
        PipeBarrier<PIPE_V>();
        Exp(weights, weights, count + 1);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(reduced, weights, count, 1, 1, 1, 8);
        Cast(data, values, RoundMode::CAST_NONE, count * args.width);
        PipeBarrier<PIPE_ALL>();
        float factor = weights.GetValue(count);
        maximum[member] = next;
        mass[member] = mass[member] * factor + reduced.GetValue(0);
        Muls(accum, accum, factor, args.width);
        if (vectorWeights) {
            auto expanded = broadcastWeights.Get<float>();
            Brcb(expanded, weights, static_cast<uint8_t>((count + 7) / 8),
                 BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            const uint8_t stride = static_cast<uint8_t>(args.width / 8);
            BinaryRepeatParams product{1, 1, 0, stride, stride, 1};
            if (args.tile == 48 && args.width >= 128) {
                const uint8_t repeats = static_cast<uint8_t>(count);
                const int32_t fullWidth = args.width / 64 * 64;
                SetVectorMask<float, MaskMode::NORMAL>(64);
                for (int32_t feature = 0; feature < fullWidth; feature += 64) {
                    Mul<float, false>(data[feature], data[feature], expanded,
                                      MASK_PLACEHOLDER, repeats, product);
                }
                ResetMask();
                if (fullWidth < args.width) {
                    Mul(data[fullWidth], data[fullWidth], expanded,
                        args.width - fullWidth, repeats, product);
                }
            } else {
                for (int32_t feature = 0; feature < args.width; feature += 64) {
                    int32_t lanes = args.width - feature < 64 ? args.width - feature : 64;
                    Mul(data[feature], data[feature], expanded, lanes,
                        static_cast<uint8_t>(count), product);
                }
            }
        } else {
            for (int32_t row = 0; row < count; ++row) {
                auto source = data[row * args.width];
                Muls(source, source, weights.GetValue(row), args.width);
            }
        }
        PipeBarrier<PIPE_V>();
        for (int32_t active = count; active > 1; active = (active + 1) / 2) {
            int32_t halfRows = (active + 1) / 2;
            Add(data, data, data[halfRows * args.width], (active - halfRows) * args.width);
            PipeBarrier<PIPE_V>();
        }
        Add(accum, accum, data, args.width);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Store(int64_t row, int32_t split, int32_t member) {
        auto accum = sums.Get<float>()[member * args.width];
        if (args.splits == 1) {
            if (mass[member] > 0.0f) {
                Muls(accum, accum, 1.0f / mass[member], args.width);
                PipeBarrier<PIPE_V>();
            }
            auto converted = outputQueue.AllocTensor<bfloat16_t>();
            Cast(converted, accum, RoundMode::CAST_RINT, args.width);
            outputQueue.EnQue(converted);
            auto ready = outputQueue.DeQue<bfloat16_t>();
            DataCopy(destination[row * args.width], ready, args.width);
            outputQueue.FreeTensor(ready);
        } else {
            auto record = outputQueue.AllocTensor<float>();
            Adds(record[8], accum, 0.0f, args.width);
            record.SetValue(0, maximum[member]);
            record.SetValue(1, mass[member]);
            PipeBarrier<PIPE_ALL>();
            outputQueue.EnQue(record);
            auto ready = outputQueue.DeQue<float>();
            int32_t pitch = args.width + 8;
            DataCopy(partials[(row * args.splits + split) * pitch], ready, pitch);
            outputQueue.FreeTensor(ready);
        }
    }

    __aicore__ inline void Task(int64_t task, int64_t groups, int64_t tiles) {
        int32_t split = task % args.splits;
        task /= args.splits;
        int64_t group = task % groups;
        task /= groups;
        int64_t batch = task / args.kvHeads;
        int64_t kvHead = task % args.kvHeads;
        int64_t ratio = args.heads / args.kvHeads;
        int64_t firstHead = kvHead * ratio + (args.queries == 1 ? group * args.subgroup : 0);
        int64_t firstRow = args.queries == 1 ? 0 : group * args.subgroup;
        int64_t remaining = (args.queries == 1 ? ratio : args.queries) - group * args.subgroup;
        int32_t members = remaining < args.subgroup ? remaining : args.subgroup;
        int64_t begin = tiles * split / args.splits;
        int64_t end = tiles * (split + 1) / args.splits;
        int64_t keyBase = args.key.Offset(batch, kvHead, 0);
        int64_t valueBase = args.value.Offset(batch, kvHead, 0);
        Initialize(batch, firstHead, firstRow, members);
        Prefetch(keyBase, valueBase, begin * args.tile);
        for (int64_t tileId = begin; tileId < end; ++tileId) {
            int64_t start = tileId * args.tile;
            int32_t count = TileRows(start);
            if (tileId + 1 < end) Prefetch(keyBase, valueBase, start + args.tile);
            auto keys = keyQueue.DeQue<bfloat16_t>();
            auto values = valueQueue.DeQue<bfloat16_t>();
            for (int32_t member = 0; member < members; ++member) {
                int64_t head = firstHead + (args.queries == 1 ? member : 0);
                int64_t row = firstRow + (args.queries == 1 ? 0 : member);
                auto scores = stats.Get<float>();
                Scores(keys, member, count, scores);
                if (ApplyMask(scores, args.mask.Offset(batch, head, row) + start * args.maskKey, count))
                    Update(values, member, count, scores);
            }
            keyQueue.FreeTensor(keys);
            valueQueue.FreeTensor(values);
        }
        int64_t outputRow = (batch * args.heads + firstHead) * args.queries + firstRow;
        for (int32_t member = 0; member < members; ++member)
            Store(outputRow + member, split, member);
    }

public:
    __aicore__ inline void Run(TPipe &pipe, GM_ADDR queryPtr, GM_ADDR keyPtr, GM_ADDR valuePtr,
                               GM_ADDR maskPtr, GM_ADDR outputPtr, GM_ADDR partialPtr,
                               const AttentionArgs &params) {
        args = params;
        masked = maskPtr != nullptr;
        vectorWeights = args.queries == 1 && args.heads == args.kvHeads &&
                        (args.tile == 32 || (!masked && args.tile == 48) || args.tile == 64);
        vectorMask = masked && vectorWeights && args.maskKey == 1;
        query.SetGlobalBuffer((__gm__ bfloat16_t *)queryPtr);
        key.SetGlobalBuffer((__gm__ bfloat16_t *)keyPtr);
        value.SetGlobalBuffer((__gm__ bfloat16_t *)valuePtr);
        if (masked) mask.SetGlobalBuffer((__gm__ uint8_t *)maskPtr);
        destination.SetGlobalBuffer((__gm__ bfloat16_t *)outputPtr);
        if (args.splits > 1) partials.SetGlobalBuffer((__gm__ float *)partialPtr);
        int32_t elements = args.tile * args.width;
        pipe.InitBuffer(keyQueue, 2, elements * 2);
        pipe.InitBuffer(valueQueue, 2, elements * 2);
        pipe.InitBuffer(queryQueue, 1, args.width * 2);
        pipe.InitBuffer(maskQueue, 1, args.tile);
        pipe.InitBuffer(outputQueue, 1, (args.width + 8) * 4);
        pipe.InitBuffer(work, elements * 4);
        pipe.InitBuffer(resident, args.subgroup * args.width * 4);
        pipe.InitBuffer(sums, args.subgroup * args.width * 4);
        pipe.InitBuffer(stats, 256 * 4);
        if (vectorWeights) pipe.InitBuffer(broadcastWeights, args.tile * 32);
        if (vectorMask) {
            pipe.InitBuffer(maskValues, 128 * sizeof(half));
            pipe.InitBuffer(maskBits, 32);
            pipe.InitBuffer(maskResult, 32);
            Duplicate(maskValues.Get<half>()[args.tile], static_cast<half>(0), 128 - args.tile);
            PipeBarrier<PIPE_V>();
        }
        int64_t span = args.queries == 1 ? args.heads / args.kvHeads : args.queries;
        int64_t groups = (span + args.subgroup - 1) / args.subgroup;
        int64_t tiles = (args.keys + args.tile - 1) / args.tile;
        int64_t tasks = args.batches * args.kvHeads * groups * args.splits;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum())
            Task(task, groups, tiles);
    }
};

extern "C" __global__ __aicore__ void attention_stream(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR mask, GM_ADDR output, GM_ADDR partials,
    int64_t batches, int64_t heads, int64_t kvHeads, int64_t queries, int64_t keys,
    int32_t width, int32_t tile, int32_t splits, int32_t subgroup, float scale,
    int64_t queryBatch, int64_t queryHead, int64_t queryRow,
    int64_t keyBatch, int64_t keyHead, int64_t keyRow,
    int64_t valueBatch, int64_t valueHead, int64_t valueRow,
    int64_t maskBatch, int64_t maskHead, int64_t maskRow, int64_t maskKey) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AttentionArgs args{batches, heads, kvHeads, queries, keys, width, tile, splits, subgroup, scale,
                       {queryBatch, queryHead, queryRow}, {keyBatch, keyHead, keyRow},
                       {valueBatch, valueHead, valueRow}, {maskBatch, maskHead, maskRow}, maskKey};
    TPipe pipe;
    StreamingAttention kernel;
    kernel.Run(pipe, query, key, value, mask, output, partials, args);
}
