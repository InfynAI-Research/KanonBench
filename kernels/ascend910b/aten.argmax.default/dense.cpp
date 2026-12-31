#include "kernel_operator.h"

#define KANON_TUNE_TILE_N 8192

using namespace AscendC;

namespace {
constexpr int32_t Tile = KANON_TUNE_TILE_N;
constexpr int32_t Lanes = 64;
constexpr int32_t ScratchBytes = 8192;
constexpr int32_t RecordWords = 8;
constexpr int32_t MaxBlocks = 48;
static_assert(Tile > 0 && Tile <= 16384 && Tile % Lanes == 0);
static_assert((2 * (Tile / Lanes) + 32) * sizeof(float) <= ScratchBytes);

template <HardEvent Event>
__aicore__ inline void SyncPipes() {
    event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(Event));
    SetFlag<Event>(event);
    WaitFlag<Event>(event);
}

class DenseArgmax {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<QuePosition::VECCALC> scratch;
    TBuf<QuePosition::VECCALC> masks;
    TBuf<QuePosition::VECCALC> winner;
    GlobalTensor<float> source;
    GlobalTensor<int64_t> result;

    __aicore__ inline void Load(int64_t offset, int32_t count) {
        auto local = inputs.AllocTensor<float>();
        // Compare scans complete vector repeats. Only the last repeat can be partial.
        if (count % Lanes) {
            Duplicate<float>(local[(count / Lanes) * Lanes], 0.0f, Lanes);
            SyncPipes<HardEvent::V_MTE2>();
        }
        if (count % 8 == 0) {
            DataCopy(local, source[offset], count);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> padding{true, 0, static_cast<uint8_t>(8 - count % 8), 0.0f};
            DataCopyPad(local, source[offset], params, padding);
        }
        inputs.EnQue(local);
    }

    __aicore__ inline bool AnyNan(LocalTensor<uint8_t> mask) {
        static_assert((256 + 128 + 64) * sizeof(uint16_t) <= ScratchBytes);
        auto bits = mask.ReinterpretCast<uint16_t>();
        auto fold256 = scratch.Get<uint16_t>();
        auto fold128 = fold256[256];
        auto fold64 = fold256[384];
        PipeBarrier<PIPE_V>();
        Or(fold256, bits, bits[256], 256);
        PipeBarrier<PIPE_V>();
        Or(fold128, fold256, fold256[128], 128);
        PipeBarrier<PIPE_V>();
        Or(fold64, fold128, fold128[64], 64);
        SyncPipes<HardEvent::V_S>();
        auto words = fold64.ReinterpretCast<uint64_t>();
        uint64_t combined = 0;
        #pragma unroll
        for (int32_t word = 0; word < 16; ++word) {
            combined |= words.GetValue(word);
        }
        SyncPipes<HardEvent::S_V>();
        return combined != 0;
    }

    __aicore__ inline int32_t First(int32_t count) {
        SyncPipes<HardEvent::V_S>();
        auto words = masks.Get<uint64_t>();
        const int32_t fullWords = count / Lanes;
        const int32_t tail = count % Lanes;
        int32_t word = 0;
        uint64_t bits = 0;
        for (; word + 8 <= fullWords; word += 8) {
            const uint64_t bits0 = words.GetValue(word);
            const uint64_t bits1 = words.GetValue(word + 1);
            const uint64_t bits2 = words.GetValue(word + 2);
            const uint64_t bits3 = words.GetValue(word + 3);
            const uint64_t bits4 = words.GetValue(word + 4);
            const uint64_t bits5 = words.GetValue(word + 5);
            const uint64_t bits6 = words.GetValue(word + 6);
            const uint64_t bits7 = words.GetValue(word + 7);
            const uint64_t combined = ((bits0 | bits1) | (bits2 | bits3)) |
                                      ((bits4 | bits5) | (bits6 | bits7));
            if (combined == 0) {
                continue;
            }
            if (bits0) {
                bits = bits0;
            } else if (bits1) {
                bits = bits1;
                word += 1;
            } else if (bits2) {
                bits = bits2;
                word += 2;
            } else if (bits3) {
                bits = bits3;
                word += 3;
            } else if (bits4) {
                bits = bits4;
                word += 4;
            } else if (bits5) {
                bits = bits5;
                word += 5;
            } else if (bits6) {
                bits = bits6;
                word += 6;
            } else {
                bits = bits7;
                word += 7;
            }
            break;
        }
        if (!bits) {
            for (; word < fullWords; ++word) {
                bits = words.GetValue(word);
                if (bits) {
                    break;
                }
            }
            if (word == fullWords && tail) {
                bits = words.GetValue(word) & ((uint64_t(1) << tail) - 1);
            }
        }
        int32_t found = -1;
        if (bits) {
            found = word * Lanes + 63 - CountLeadingZero(bits & (uint64_t(0) - bits));
        }
        SyncPipes<HardEvent::S_V>();
        return found;
    }

    __aicore__ inline float Maximum(LocalTensor<float> local, int32_t count) {
        auto tmp = scratch.Get<float>();
        auto value = winner.Get<float>();
        ReduceMax<float>(value, local, tmp, count, false);
        SyncPipes<HardEvent::V_S>();
        float maximum = value.GetValue(0);
        SyncPipes<HardEvent::S_V>();
        return maximum;
    }

    __aicore__ inline void Store(int64_t index) {
        auto local = outputs.AllocTensor<int64_t>();
        local.SetValue(0, index);
        SyncPipes<HardEvent::S_MTE3>();
        outputs.EnQue(local);
        auto ready = outputs.DeQue<int64_t>();
        DataCopyExtParams params{1, 8, 0, 0, 0};
        DataCopyPad(result, ready, params);
        outputs.FreeTensor(ready);
    }

    __aicore__ inline void StoreRecord(GM_ADDR workspace, float value, int32_t hasNan, int64_t index) {
        GlobalTensor<float> records;
        records.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace) + GetBlockIdx() * RecordWords, RecordWords);
        auto local = outputs.AllocTensor<float>();
        local.SetValue(0, value);
        local.ReinterpretCast<int32_t>().SetValue(1, hasNan);
        auto indices = local.ReinterpretCast<int64_t>();
        indices.SetValue(1, index);
        indices.SetValue(2, 0);
        indices.SetValue(3, 0);
        SyncPipes<HardEvent::S_MTE3>();
        outputs.EnQue(local);
        auto ready = outputs.DeQue<float>();
        DataCopy(records, ready, RecordWords);
        outputs.FreeTensor(ready);
    }

public:
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR output, int64_t length) {
        const int64_t blocks = GetBlockNum();
        const int64_t block = GetBlockIdx();
        int64_t base = 0;
        if (blocks > 1) {
            const int64_t tiles = (length + Tile - 1) / Tile;
            base = (tiles * block / blocks) * Tile;
            const int64_t end = (tiles * (block + 1) / blocks) * Tile;
            length = (end < length ? end : length) - base;
        } else {
            result.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(output), 1);
        }
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input) + base, length);
        pipe.InitBuffer(inputs, 2, Tile * sizeof(float));
        pipe.InitBuffer(outputs, 1, 32);
        pipe.InitBuffer(scratch, ScratchBytes);
        pipe.InitBuffer(masks, ((Tile + 255) / 256) * 32);
        pipe.InitBuffer(winner, 32);
        auto mask = masks.Get<uint8_t>();
        int64_t bestIndex = 0;
        float bestValue = 0.0f;
        int32_t hasNan = 0;
        Load(0, length < Tile ? static_cast<int32_t>(length) : Tile);
        for (int64_t offset = 0; offset < length; offset += Tile) {
            int64_t remaining = length - offset;
            int32_t count = remaining < Tile ? static_cast<int32_t>(remaining) : Tile;
            if (remaining > Tile) {
                int64_t next = remaining - Tile;
                Load(offset + Tile, next < Tile ? static_cast<int32_t>(next) : Tile);
            }
            auto local = inputs.DeQue<float>();
            uint32_t rounded = (count + Lanes - 1) / Lanes * Lanes;
            Compare(mask, local, local, CMPMODE::NE, rounded);
            int32_t nanIndex = -1;
            if (Tile != 8192 || count != Tile || AnyNan(mask)) {
                nanIndex = First(count);
            }
            if (nanIndex >= 0) {
                bestIndex = offset + nanIndex;
                hasNan = 1;
                bestValue = local.GetValue(nanIndex);
                inputs.FreeTensor(local);
                if (remaining > Tile) {
                    auto prefetched = inputs.DeQue<float>();
                    inputs.FreeTensor(prefetched);
                }
                break;
            }
            float maximum = Maximum(local, count);
            if (offset == 0 || maximum > bestValue) {
                Compares(mask, local, maximum, CMPMODE::EQ, rounded);
                int32_t index = First(count);
                bestValue = maximum;
                bestIndex = offset + index;
            }
            inputs.FreeTensor(local);
        }
        if (blocks == 1) {
            Store(bestIndex);
        } else {
            StoreRecord(output, bestValue, hasNan, base + bestIndex);
        }
    }

    __aicore__ inline void Merge(GM_ADDR workspace, GM_ADDR output, uint32_t blocks) {
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace), blocks * RecordWords);
        result.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(output), 1);
        pipe.InitBuffer(inputs, 1, MaxBlocks * RecordWords * sizeof(float));
        pipe.InitBuffer(outputs, 1, 32);
        auto local = inputs.AllocTensor<float>();
        DataCopy(local, source, blocks * RecordWords);
        inputs.EnQue(local);
        auto records = inputs.DeQue<float>();
        SyncPipes<HardEvent::MTE2_S>();
        auto flags = records.ReinterpretCast<int32_t>();
        auto indices = records.ReinterpretCast<int64_t>();
        uint32_t best = 0;
        float bestValue = records.GetValue(0);
        for (uint32_t block = 0; block < blocks; ++block) {
            const uint32_t offset = block * RecordWords;
            if (flags.GetValue(offset + 1) != 0) {
                best = block;
                break;
            }
            const float value = records.GetValue(offset);
            if (value > bestValue) {
                bestValue = value;
                best = block;
            }
        }
        const int64_t index = indices.GetValue(best * (RecordWords / 2) + 1);
        inputs.FreeTensor(records);
        Store(index);
    }
};
}

extern "C" __global__ __aicore__ void argmax_dense(GM_ADDR input, GM_ADDR output, int64_t length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DenseArgmax kernel;
    kernel.Run(input, output, length);
}

extern "C" __global__ __aicore__ void argmax_dense_merge(GM_ADDR workspace, GM_ADDR output, uint32_t blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DenseArgmax kernel;
    kernel.Merge(workspace, output, blocks);
}
