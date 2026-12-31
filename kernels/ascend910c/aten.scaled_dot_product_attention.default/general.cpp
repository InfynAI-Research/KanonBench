#include "kernel_operator.h"

using namespace AscendC;

struct GeneralArgs {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR mask;
    GM_ADDR output;
    __gm__ int64_t *meta;
    int64_t rank, rows, queries, keys, width, valueWidth;
    int32_t dtype, maskType, causal;
    float scale, dropout;
    uint64_t seed;
};

struct RowOffsets {
    int64_t query, key, value, mask;
};

__aicore__ inline RowOffsets Locate(const GeneralArgs &args, int64_t row) {
    auto strides = args.meta + args.rank * 5;
    int64_t position = row % args.queries;
    int64_t index = row / args.queries;
    RowOffsets offsets{position * strides[0], 0, 0, position * strides[6]};
    for (int64_t axis = args.rank - 1; axis >= 0; --axis) {
        auto info = args.meta + axis * 5;
        int64_t coordinate = index % info[0];
        index /= info[0];
        offsets.query += coordinate * info[1];
        offsets.key += (axis == args.rank - 1 ? coordinate / strides[8] : coordinate) * info[2];
        offsets.value += (axis == args.rank - 1 ? coordinate / strides[9] : coordinate) * info[3];
        offsets.mask += coordinate * info[4];
    }
    return offsets;
}

__aicore__ inline float Uniform(uint64_t seed, uint64_t index) {
    uint64_t bits = seed + (index + 1) * 0x9e3779b97f4a7c15ULL;
    bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    bits ^= bits >> 31;
    int32_t sample = static_cast<int32_t>(bits >> 40);
    return static_cast<float>(sample) * (1.0f / 16777216.0f);
}

class GeneralAttention {
    using Acc = float;
    TBuf<QuePosition::VECCALC> conversion, exponential;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    GeneralArgs args;

    __aicore__ inline Acc Read(GM_ADDR address, int64_t offset, int32_t type) {
        if (type == 0) {
            bfloat16_t element = ((__gm__ bfloat16_t *)address)[offset];
            return static_cast<Acc>(ToFloat(element));
        }
        if (type == 1) return static_cast<Acc>(((__gm__ half *)address)[offset]);
        return ((__gm__ float *)address)[offset];
    }

    __aicore__ inline Acc Exponential(Acc difference) {
        if (difference == 0) return 1;
        auto buffer = exponential.Get<float>();
        buffer.SetValue(0, difference);
        PipeBarrier<PIPE_ALL>();
        Exp(buffer, buffer, 1);
        PipeBarrier<PIPE_ALL>();
        return buffer.GetValue(0);
    }

    __aicore__ inline Acc Dot(const RowOffsets &offsets, int64_t token) {
        auto strides = args.meta + args.rank * 5;
        int64_t keyBase = offsets.key + token * strides[2];
        Acc total = 0;
        for (int64_t start = 0; start < args.width; start += 64) {
            int64_t length = args.width - start < 64 ? args.width - start : 64;
            Acc chunk = 0;
            for (int64_t lane = 0; lane < length; ++lane) {
                int64_t feature = start + lane;
                chunk += Read(args.query, offsets.query + feature * strides[1], args.dtype) *
                         Read(args.key, keyBase + feature * strides[3], args.dtype);
            }
            total += chunk;
        }
        return total * static_cast<Acc>(args.scale);
    }

    template<class Storage>
    __aicore__ inline void WriteConverted(int64_t offset, int32_t length, LocalTensor<float> source) {
        auto converted = outputQueue.AllocTensor<Storage>();
        Cast(converted, source, RoundMode::CAST_RINT, length);
        outputQueue.EnQue(converted);
        auto ready = outputQueue.DeQue<Storage>();
        GlobalTensor<Storage> output;
        output.SetGlobalBuffer((__gm__ Storage *)args.output);
        DataCopyExtParams copy{1, static_cast<uint32_t>(length * sizeof(Storage)), 0, 0, 0};
        DataCopyPad(output[offset], ready, copy);
        outputQueue.FreeTensor(ready);
    }

    __aicore__ inline void Store(int64_t offset, int32_t length, Acc *numerator, Acc mass) {
        Acc inverse = mass == 0 ? 0 : static_cast<Acc>(1) / mass;
        if (args.dtype >= 2) {
            for (int32_t lane = 0; lane < length; ++lane)
                ((__gm__ Acc *)args.output)[offset + lane] = numerator[lane] * inverse;
            return;
        }
        auto source = conversion.Get<float>();
        PipeBarrier<PIPE_ALL>();
        for (int32_t lane = 0; lane < length; ++lane)
            source.SetValue(lane, static_cast<float>(numerator[lane] * inverse));
        PipeBarrier<PIPE_ALL>();
        if (args.dtype == 0) WriteConverted<bfloat16_t>(offset, length, source);
        else WriteConverted<half>(offset, length, source);
    }

    __aicore__ inline void Compute(int64_t row, int64_t column) {
        RowOffsets offsets = Locate(args, row);
        auto strides = args.meta + args.rank * 5;
        int32_t length = args.valueWidth - column < 64 ? args.valueWidth - column : 64;
        Acc numerator[64];
        for (int32_t lane = 0; lane < length; ++lane) numerator[lane] = 0;
        Acc maximum = 0, mass = 0;
        int64_t limit = args.keys;
        if (args.causal && row % args.queries + 1 < limit) limit = row % args.queries + 1;
        if (args.dropout == 1.0f) limit = 0;
        for (int64_t tile = 0; tile < limit; tile += 16) {
            int64_t end = limit - tile < 16 ? limit : tile + 16;
            Acc scores[16];
            bool keep[16];
            Acc next = maximum;
            bool valid = mass != 0;
            bool any = false;
            for (int64_t token = tile; token < end; ++token) {
                int32_t slot = token - tile;
                int64_t maskOffset = offsets.mask + token * strides[7];
                keep[slot] = false;
                if (args.maskType == 4 && !((__gm__ uint8_t *)args.mask)[maskOffset]) continue;
                Acc bias = 0;
                if (args.maskType >= 0 && args.maskType != 4)
                    bias = Read(args.mask, maskOffset, args.maskType);
                if (bias == -__builtin_inff()) continue;
                Acc score = Dot(offsets, token) + bias;
                if (score == -__builtin_inff()) continue;
                scores[slot] = score;
                keep[slot] = true;
                if (!valid || score > next) next = score;
                valid = true;
                any = true;
            }
            if (!any) continue;
            Acc factor = mass == 0 ? 0 : Exponential(maximum - next);
            mass *= factor;
            for (int32_t lane = 0; lane < length; ++lane) numerator[lane] *= factor;
            maximum = next;
            for (int64_t token = tile; token < end; ++token) {
                int32_t slot = token - tile;
                if (!keep[slot]) continue;
                Acc weight = Exponential(scores[slot] - maximum);
                mass += weight;
                if (args.dropout > 0.0f) {
                    if (Uniform(args.seed, static_cast<uint64_t>(row) * args.keys + token) < args.dropout) continue;
                    weight /= 1.0f - args.dropout;
                }
                int64_t base = offsets.value + token * strides[4] + column * strides[5];
                for (int32_t lane = 0; lane < length; ++lane)
                    numerator[lane] += weight * Read(args.value, base + lane * strides[5], args.dtype);
            }
        }
        Store(row * args.valueWidth + column, length, numerator, mass);
    }

public:
    __aicore__ inline void Run(TPipe &pipe, const GeneralArgs &params) {
        args = params;
        pipe.InitBuffer(conversion, 64 * sizeof(float));
        pipe.InitBuffer(exponential, 32);
        pipe.InitBuffer(outputQueue, 1, 64 * sizeof(half));
        int64_t chunks = (args.valueWidth + 63) / 64;
        for (int64_t task = GetBlockIdx(); task < args.rows * chunks; task += GetBlockNum())
            Compute(task / chunks, (task % chunks) * 64);
    }
};

extern "C" __global__ __aicore__ void attention_general(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR mask, GM_ADDR output, GM_ADDR metadata,
    int64_t rank, int64_t rows, int64_t queries, int64_t keys, int64_t width, int64_t valueWidth,
    int32_t dtype, int32_t maskType, int32_t causal, float scale, float dropout, uint64_t seed) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GeneralArgs args{query, key, value, mask, output, (__gm__ int64_t *)metadata, rank, rows,
                     queries, keys, width, valueWidth, dtype, maskType, causal, scale, dropout, seed};
    TPipe pipe;
    GeneralAttention kernel;
    kernel.Run(pipe, args);
}
