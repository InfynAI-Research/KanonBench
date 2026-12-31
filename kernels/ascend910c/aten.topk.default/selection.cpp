#include "kernel_operator.h"

using namespace AscendC;

template<bool Copy, bool Zero>
__aicore__ inline void Publish(GM_ADDR input, GM_ADDR values, GM_ADDR indices, uint32_t rows) {
    constexpr uint32_t tile = 256;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, tile * 12);
    LocalTensor<uint32_t> local = storage.Get<uint32_t>();
    for (uint64_t start = uint64_t(GetBlockIdx()) * tile; start < rows;
         start += uint64_t(GetBlockNum()) * tile) {
    uint32_t count = rows - start < tile ? uint32_t(rows - start) : tile;
    auto source = reinterpret_cast<__gm__ uint32_t *>(input) + start;
    auto destination = reinterpret_cast<__gm__ uint32_t *>(values) + start;
    auto positions = reinterpret_cast<__gm__ int64_t *>(indices) + start;
    if (count == 1) {
        if constexpr (Copy) destination[0] = source[0];
        if constexpr (Zero) positions[0] = 0;
        break;
    }
    if constexpr (Copy) {
        GlobalTensor<uint32_t> src, dst;
        src.SetGlobalBuffer(source, count);
        dst.SetGlobalBuffer(destination, count);
        DataCopyExtParams bytes{1, count * 4, 0, 0, 0};
        DataCopyPad(local, src, bytes, DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyPad(dst, local, bytes);
    }
    if constexpr (Zero) {
        GlobalTensor<uint32_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(positions), count * 2);
        auto zeros = local[tile];
        Duplicate(zeros, uint32_t(0), count * 2);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(dst, zeros, DataCopyExtParams{1, count * 8, 0, 0, 0});
    }
    if (start + uint64_t(GetBlockNum()) * tile < rows) {
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    }
}

extern "C" __global__ __aicore__ void publish_both(GM_ADDR input, GM_ADDR values, GM_ADDR indices, uint32_t rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Publish<true, true>(input, values, indices, rows);
}

constexpr uint32_t READ_TILE = 512;
constexpr uint32_t HEAP_CAPACITY = 2048;

__aicore__ inline uint32_t RankBits(uint32_t bits) {
    uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0xffffffffu;
    if (magnitude == 0) return 0x80000000u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__aicore__ inline bool Better(uint32_t a, uint32_t ai, uint32_t b, uint32_t bi) {
    uint32_t x = RankBits(a), y = RankBits(b);
    return x > y || (x == y && ai < bi);
}

template<class V, class I>
__aicore__ inline void Sink(V &v, I &idx, uint32_t size, uint32_t pos,
                           uint32_t bits, uint32_t col) {
    while (pos < size / 2) {
        uint32_t child = pos * 2 + 1;
        uint32_t cv = v.GetValue(child);
        uint32_t ci = uint32_t(idx.GetValue(child));
        if (child + 1 < size) {
            uint32_t rv = v.GetValue(child + 1);
            uint32_t ri = uint32_t(idx.GetValue(child + 1));
            if (Better(cv, ci, rv, ri)) {
                ++child;
                cv = rv;
                ci = ri;
            }
        }
        if (!Better(bits, col, cv, ci)) break;
        v.SetValue(pos, cv);
        idx.SetValue(pos, int64_t(ci));
        pos = child;
    }
    v.SetValue(pos, bits);
    idx.SetValue(pos, int64_t(col));
}

__aicore__ inline void ReadTile(LocalTensor<uint32_t> local, GlobalTensor<uint32_t> &src,
                                uint32_t offset, uint32_t width, uint32_t slot) {
    uint32_t n = width - offset < READ_TILE ? width - offset : READ_TILE;
    DataCopyPad(local[slot * READ_TILE], src[offset], DataCopyExtParams{1, n * 4, 0, 0, 0},
                DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(slot);
}

template<class V, class I>
__aicore__ inline void SelectHeap(LocalTensor<uint32_t> local, GlobalTensor<uint32_t> &src,
                                  V &v, I &idx, uint32_t width, uint32_t k) {
    uint32_t worst = 0, worstCol = 0;
    #pragma unroll
    for (uint32_t slot = 0; slot < 2; ++slot) {
        if (slot * READ_TILE < width) ReadTile(local, src, slot * READ_TILE, width, slot);
    }
    uint32_t slot = 0;
    for (uint64_t base = 0; base < width; base += READ_TILE) {
        WaitFlag<HardEvent::MTE2_S>(slot);
        uint32_t n = width - base < READ_TILE ? uint32_t(width - base) : READ_TILE;
        auto chunk = local[slot * READ_TILE];
        for (uint32_t j = 0; j < n; ++j) {
            uint32_t col = uint32_t(base) + j;
            uint32_t bits = chunk.GetValue(j);
            if (col < k) {
                v.SetValue(col, bits);
                idx.SetValue(col, int64_t(col));
                if (col + 1 == k) {
                    for (uint32_t p = k / 2; p > 0; --p) {
                        uint32_t at = p - 1;
                        Sink(v, idx, k, at, v.GetValue(at), uint32_t(idx.GetValue(at)));
                    }
                    worst = v.GetValue(0);
                    worstCol = uint32_t(idx.GetValue(0));
                }
            } else if (Better(bits, col, worst, worstCol)) {
                Sink(v, idx, k, 0, bits, col);
                worst = v.GetValue(0);
                worstCol = uint32_t(idx.GetValue(0));
            }
        }
        if (base + 2 * READ_TILE < width) {
            SetFlag<HardEvent::S_MTE2>(slot);
            WaitFlag<HardEvent::S_MTE2>(slot);
            ReadTile(local, src, uint32_t(base + 2 * READ_TILE), width, slot);
        }
        slot ^= 1;
    }
    for (uint32_t end = k - 1; end > 0; --end) {
        uint32_t bits = v.GetValue(end);
        uint32_t col = uint32_t(idx.GetValue(end));
        v.SetValue(end, v.GetValue(0));
        idx.SetValue(end, idx.GetValue(0));
        Sink(v, idx, end, 0, bits, col);
    }
}

template<bool LocalHeap>
__global__ __aicore__ void select_rows(GM_ADDR input, GM_ADDR values, GM_ADDR indices,
                                      uint32_t rows, uint32_t width, uint32_t k) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 2 * READ_TILE * 4 + (LocalHeap ? HEAP_CAPACITY * 12 : 0));
    auto local = storage.Get<uint32_t>();
    for (uint64_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        GlobalTensor<uint32_t> src, dst;
        GlobalTensor<int64_t> pos;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(input) + row * width, width);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(values) + row * k, k);
        pos.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(indices) + row * k, k);
        if constexpr (LocalHeap) {
            auto v = local[2 * READ_TILE];
            auto idx = local[2 * READ_TILE + HEAP_CAPACITY].ReinterpretCast<int64_t>();
            SelectHeap(local, src, v, idx, width, k);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopyPad(dst, v, DataCopyExtParams{1, k * 4, 0, 0, 0});
            DataCopyPad(pos, idx, DataCopyExtParams{1, k * 8, 0, 0, 0});
            if (row + GetBlockNum() < rows) {
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            }
        } else {
            SelectHeap(local, src, dst, pos, width, k);
        }
        if (row + GetBlockNum() < rows) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
    }
}

extern "C" void launch_selection(void *stream, uint8_t *input, uint8_t *values, uint8_t *indices, uint32_t rows, uint32_t width, uint32_t count) {
    if (!rows || !count) return;
    constexpr uint32_t maxBlocks = 48;
    if (width == 1) {
        uint32_t tiles = (rows - 1) / 256 + 1;
        uint32_t blocks = tiles < maxBlocks ? tiles : maxBlocks;
        publish_both<<<blocks, nullptr, stream>>>(input, values, indices, rows);
    } else if (count <= HEAP_CAPACITY) {
        uint32_t blocks = rows < maxBlocks ? rows : maxBlocks;
        select_rows<true><<<blocks, nullptr, stream>>>(input, values, indices, rows, width, count);
    } else {
        select_rows<false><<<1, nullptr, stream>>>(input, values, indices, rows, width, count);
    }
}
