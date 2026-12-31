#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t TileElements = 4096;

extern "C" __global__ __aicore__ void add_bfloat_whole(GM_ADDR input, GM_ADDR other, GM_ADDR output,
                                                       uint32_t length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<bfloat16_t> left, right, result;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    right.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(other));
    left.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    right.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    constexpr uint32_t tile = 32768;
    // Use distinct bank groups for both inputs and the result.
    static_assert(6 * tile + 512 <= 203136);
    LocalTensor<bfloat16_t> lhs(TPosition::VECIN, 0, tile);
    LocalTensor<bfloat16_t> rhs(TPosition::VECIN, 2 * tile + 256, tile);
    LocalTensor<bfloat16_t> sum(TPosition::VECOUT, 4 * tile + 512, tile);
    DataCopy(lhs, left, length);
    DataCopy(rhs, right, length);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto x = (__ubuf__ bfloat16_t*)lhs.GetPhyAddr();
    auto y = (__ubuf__ bfloat16_t*)rhs.GetPhyAddr();
    auto z = (__ubuf__ bfloat16_t*)sum.GetPhyAddr();
    constexpr uint32_t lanes = 256 / sizeof(bfloat16_t);
    const uint16_t pairs = length / (2 * lanes);
    const uint16_t tail = (length / lanes) & 1;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __VEC_SCOPE__ {
        auto valid = Reg::CreateMask<bfloat16_t>();
        Reg::RegTensor<bfloat16_t> a0, a1, b0, b1, c0, c1;
        for (uint16_t i = 0; i < pairs; ++i) {
            uint32_t p = 2 * lanes * i;
            Reg::LoadAlign(a0, x + p);
            Reg::LoadAlign(b0, y + p);
            Reg::LoadAlign(a1, x + p + lanes);
            Reg::LoadAlign(b1, y + p + lanes);
            Reg::Add(c0, a0, b0, valid);
            Reg::Add(c1, a1, b1, valid);
            Reg::StoreAlign(z + p, c0, valid);
            Reg::StoreAlign(z + p + lanes, c1, valid);
        }
        for (uint16_t j = 0; j < tail; ++j) {
            uint32_t p = 2 * lanes * pairs;
            Reg::LoadAlign(a0, x + p);
            Reg::LoadAlign(b0, y + p);
            Reg::Add(c0, a0, b0, valid);
            Reg::StoreAlign(z + p, c0, valid);
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(result, sum, length);
}

template <bool Refill>
__aicore__ inline void StreamConsume(LocalTensor<float> buffer, GlobalTensor<float> left,
                                     GlobalTensor<float> right, GlobalTensor<float> result,
                                     int64_t offset, uint32_t slot, uint32_t count,
                                     uint32_t refillCount, bool reused) {
    constexpr uint32_t tile = 6144;
    auto lhs = buffer[slot * 3 * tile];
    auto rhs = lhs[tile];
    auto sum = lhs[2 * tile];
    WaitFlag<HardEvent::MTE2_V>(slot);
    if (reused) WaitFlag<HardEvent::MTE3_V>(slot);
    Add(sum, lhs, rhs, count);
    if constexpr (Refill) {
        SetFlag<HardEvent::V_MTE2>(slot);
    }
    SetFlag<HardEvent::V_MTE3>(slot);
    if constexpr (Refill) {
        WaitFlag<HardEvent::V_MTE2>(slot);
        DataCopy(lhs, left[offset + 2 * tile], refillCount);
        DataCopy(rhs, right[offset + 2 * tile], refillCount);
        SetFlag<HardEvent::MTE2_V>(slot);
    }
    WaitFlag<HardEvent::V_MTE3>(slot);
    DataCopy(result[offset], sum, count);
    if constexpr (Refill) {
        SetFlag<HardEvent::MTE3_V>(slot);
    }
}

extern "C" __global__ __aicore__ void add_stream(GM_ADDR input, GM_ADDR other, GM_ADDR output, int64_t length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 6144;
    constexpr uint32_t bytes = 6 * tile * sizeof(float);
    static_assert(bytes <= 203136);
    const int64_t vectors = length / 64;
    const int64_t block = GetBlockIdx();
    const int64_t begin = (vectors * block / GetBlockNum()) * 64;
    const int64_t end = (vectors * (block + 1) / GetBlockNum()) * 64;
    GlobalTensor<float> left, right, result;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input));
    right.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(other));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
    TPipe pipe;
    TBuf<QuePosition::VECCALC> storage;
    pipe.InitBuffer(storage, bytes);
    auto buffer = storage.Get<float>();
    DataCopy(buffer, left[begin], tile);
    DataCopy(buffer[tile], right[begin], tile);
    SetFlag<HardEvent::MTE2_V>(0);
    DataCopy(buffer[3 * tile], left[begin + tile], tile);
    DataCopy(buffer[4 * tile], right[begin + tile], tile);
    SetFlag<HardEvent::MTE2_V>(1);
    int64_t offset = begin;
    uint32_t slot = 0;
    while (end - offset > 3 * tile) {
        StreamConsume<true>(buffer, left, right, result, offset, slot, tile, tile,
                            offset - begin >= 2 * tile);
        offset += tile;
        slot ^= 1;
    }
    if (end - offset > 2 * tile) {
        const uint32_t tail = static_cast<uint32_t>(end - offset - 2 * tile);
        StreamConsume<true>(buffer, left, right, result, offset, slot, tile, tail,
                            offset - begin >= 2 * tile);
        offset += tile;
        slot ^= 1;
    }
    StreamConsume<false>(buffer, left, right, result, offset, slot, tile, 0,
                         offset - begin >= 2 * tile);
    offset += tile;
    StreamConsume<false>(buffer, left, right, result, offset, slot ^ 1,
                         static_cast<uint32_t>(end - offset), 0, offset - begin >= 2 * tile);
}

template <typename Element>
__aicore__ inline void LoadTile(LocalTensor<Element> local, GlobalTensor<Element> global, uint32_t count) {
    uint32_t bytes = count * sizeof(Element);
    if ((bytes & 31) == 0 && (reinterpret_cast<uint64_t>(global.GetPhyAddr()) & 31) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<Element> padding{false, 0, 0, 0};
        DataCopyPad(local, global, params, padding);
    }
}

template <typename Element>
__aicore__ inline void StoreTile(GlobalTensor<Element> global, LocalTensor<Element> local, uint32_t count) {
    uint32_t bytes = count * sizeof(Element);
    if ((bytes & 31) == 0 && (reinterpret_cast<uint64_t>(global.GetPhyAddr()) & 31) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

template <typename Element, bool Scalar, int Depth>
class AddTiles {
    TQue<QuePosition::VECIN, Depth> leftQueue, rightQueue;
    TQue<QuePosition::VECOUT, Depth> resultQueue;
    TBuf<QuePosition::VECCALC> leftCast, rightCast;
    GlobalTensor<Element> left, right, result;

    __aicore__ inline void CopyIn(int64_t offset, uint32_t count) {
        auto lhs = leftQueue.template AllocTensor<Element>();
        LoadTile(lhs, left[offset], count);
        leftQueue.EnQue(lhs);
        if constexpr (!Scalar) {
            auto rhs = rightQueue.template AllocTensor<Element>();
            LoadTile(rhs, right[offset], count);
            rightQueue.EnQue(rhs);
        }
    }

    __aicore__ inline void Compute(uint32_t count, float scalar, float alpha) {
        auto lhs = leftQueue.template DeQue<Element>();
        auto output = resultQueue.template AllocTensor<Element>();
        if constexpr (Scalar) {
            Adds(output, lhs, scalar * alpha, count);
        } else {
            auto rhs = rightQueue.template DeQue<Element>();
            if constexpr (sizeof(Element) == 2) {
                auto accum = leftCast.Get<float>();
                auto scaled = rightCast.Get<float>();
                Cast(accum, lhs, RoundMode::CAST_NONE, count);
                Cast(scaled, rhs, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                if (alpha != 1.0f) {
                    Muls(scaled, scaled, alpha, count);
                    PipeBarrier<PIPE_V>();
                }
                Add(accum, accum, scaled, count);
                PipeBarrier<PIPE_V>();
                Cast(output, accum, RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
            } else {
                if (alpha != 1.0f) {
                    Muls(rhs, rhs, alpha, count);
                    PipeBarrier<PIPE_V>();
                }
                Add(output, lhs, rhs, count);
            }
            rightQueue.FreeTensor(rhs);
        }
        resultQueue.EnQue(output);
        leftQueue.FreeTensor(lhs);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count) {
        auto output = resultQueue.template DeQue<Element>();
        StoreTile(result[offset], output, count);
        resultQueue.FreeTensor(output);
    }

public:
    __aicore__ inline void Run(TPipe &pipe, GM_ADDR input, GM_ADDR other, GM_ADDR output,
                               int64_t length, float scalar, float alpha) {
        constexpr int64_t lanes = 256 / sizeof(Element);
        int64_t units = (length + lanes - 1) / lanes;
        int64_t block = GetBlockIdx();
        int64_t blocks = GetBlockNum();
        int64_t begin = units * block / blocks * lanes;
        int64_t end = units * (block + 1) / blocks * lanes;
        if (end > length) end = length;
        if (begin >= end) return;
        uint32_t capacity = Depth == 1 ? ((end - begin + lanes - 1) / lanes * lanes) : TileElements;
        left.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(input) + begin);
        result.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(output) + begin);
        pipe.InitBuffer(leftQueue, Depth, capacity * sizeof(Element));
        pipe.InitBuffer(resultQueue, Depth, capacity * sizeof(Element));
        if constexpr (!Scalar) {
            right.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(other) + begin);
            pipe.InitBuffer(rightQueue, Depth, capacity * sizeof(Element));
        }
        if constexpr (sizeof(Element) == 2) {
            pipe.InitBuffer(leftCast, capacity * sizeof(float));
            pipe.InitBuffer(rightCast, capacity * sizeof(float));
        }
        int64_t remaining = end - begin;
        uint32_t count = remaining > TileElements ? TileElements : remaining;
        CopyIn(0, count);
        for (int64_t offset = 0; offset < remaining; offset += TileElements) {
            int64_t next = offset + TileElements;
            uint32_t nextCount = 0;
            if constexpr (Depth == 2) {
                if (next < remaining) {
                    nextCount = remaining - next > TileElements ? TileElements : remaining - next;
                    CopyIn(next, nextCount);
                }
            }
            Compute(count, scalar, alpha);
            CopyOut(offset, count);
            count = nextCount;
        }
    }
};

constexpr Reg::CastTrait WidenBfloat = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr Reg::CastTrait NarrowBfloat = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <bool Scale>
__simd_vf__ inline void AddBfloatRegisters(__ubuf__ bfloat16_t *left, __ubuf__ bfloat16_t *right,
                                           __ubuf__ bfloat16_t *result, uint32_t count, float alpha) {
    constexpr uint32_t lanes = 256 / sizeof(float);
    uint16_t repeats = (count + lanes - 1) / lanes;
    Reg::RegTensor<bfloat16_t> lhs, rhs, output;
    Reg::RegTensor<float> accum, scaled;
    for (uint16_t index = 0; index < repeats; ++index) {
        uint32_t offset = index * lanes;
        Reg::MaskReg mask = Reg::UpdateMask<float>(count);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(lhs, left + offset);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(rhs, right + offset);
        Reg::Cast<float, bfloat16_t, WidenBfloat>(accum, lhs, mask);
        Reg::Cast<float, bfloat16_t, WidenBfloat>(scaled, rhs, mask);
        if constexpr (Scale) {
            Reg::Muls(scaled, scaled, alpha, mask);
        }
        Reg::Add(accum, accum, scaled, mask);
        Reg::Cast<bfloat16_t, float, NarrowBfloat>(output, accum, mask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(result + offset, output, mask);
    }
}

__aicore__ inline void AddBfloatTile(TPipe &pipe, GM_ADDR input, GM_ADDR other, GM_ADDR output,
                                     int64_t length, float alpha) {
    constexpr int64_t lanes = 128;
    int64_t units = (length + lanes - 1) / lanes;
    int64_t block = GetBlockIdx();
    int64_t blocks = GetBlockNum();
    int64_t begin = units * block / blocks * lanes;
    int64_t end = units * (block + 1) / blocks * lanes;
    if (end > length) end = length;
    if (begin >= end) return;
    uint32_t count = end - begin;
    GlobalTensor<bfloat16_t> left, right, result;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input) + begin);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(other) + begin);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output) + begin);
    TBuf<QuePosition::VECCALC> storage;
    pipe.InitBuffer(storage, 3 * TileElements * sizeof(bfloat16_t));
    auto lhs = storage.Get<bfloat16_t>();
    auto rhs = lhs[TileElements];
    auto sum = lhs[2 * TileElements];
    LoadTile(lhs, left, count);
    LoadTile(rhs, right, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto leftAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(lhs.GetPhyAddr());
    auto rightAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(rhs.GetPhyAddr());
    auto sumAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(sum.GetPhyAddr());
    if (alpha == 1.0f) {
        Add(sum, lhs, rhs, count);
    } else {
        AddBfloatRegisters<true>(leftAddr, rightAddr, sumAddr, count, alpha);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreTile(result, sum, count);
}

template <typename Element, bool Scalar>
__aicore__ inline void DenseAdd(GM_ADDR input, GM_ADDR other, GM_ADDR output,
                                int64_t length, float scalar, float alpha) {
    TPipe pipe;
    if (length <= static_cast<int64_t>(GetBlockNum()) * TileElements) {
        if constexpr (!Scalar && sizeof(Element) == 2) {
            AddBfloatTile(pipe, input, other, output, length, alpha);
        } else {
            AddTiles<Element, Scalar, 1> kernel;
            kernel.Run(pipe, input, other, output, length, scalar, alpha);
        }
    } else {
        AddTiles<Element, Scalar, 2> kernel;
        kernel.Run(pipe, input, other, output, length, scalar, alpha);
    }
}

extern "C" __global__ __aicore__ void add_scalar(GM_ADDR input, GM_ADDR output, int64_t length,
                                               float scalar, float alpha) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DenseAdd<float, true>(input, input, output, length, scalar, alpha);
}

extern "C" __global__ __aicore__ void add_float(GM_ADDR input, GM_ADDR other, GM_ADDR output,
                                              int64_t length, float alpha) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DenseAdd<float, false>(input, other, output, length, 0.0f, alpha);
}

extern "C" __global__ __aicore__ void add_bfloat(GM_ADDR input, GM_ADDR other, GM_ADDR output,
                                               int64_t length, float alpha) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DenseAdd<bfloat16_t, false>(input, other, output, length, 0.0f, alpha);
}

// A zero inner stride on both operands means each row has just one
// independent sum. Replicate its bit pattern, without redoing arithmetic.
template <typename T>
__simd_vf__ inline void ExpandSums(__ubuf__ T* dest, __ubuf__ T* sums,
                                   uint16_t count, uint32_t width, uint16_t groups) {
    constexpr uint32_t lanes = 256 / sizeof(T);
    Reg::RegTensor<T> value;
    for (uint16_t row = 0; row < count; ++row) {
        if constexpr (sizeof(T) == 2) {
            Reg::LoadAlign<T, Reg::LoadDist::DIST_BRC_B16>(value, sums + row);
        } else {
            Reg::LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(value, sums + row);
        }
        uint32_t remaining = width;
        for (uint16_t v = 0; v < groups; ++v) {
            auto mask = Reg::UpdateMask<T>(remaining);
            Reg::StoreAlign<T>(dest + row * width + v * lanes, value, mask);
        }
    }
}

template <typename T>
__aicore__ inline void PairRows(GM_ADDR input, GM_ADDR other, GM_ADDR output, int64_t rows,
                                uint32_t width, uint32_t batch) {
    constexpr uint32_t lanes = 256 / sizeof(T);
    constexpr uint32_t capacity = 32768 / sizeof(T);
    // Full input vector for each side, one vector of sums, packed output
    // and one guard vector for the final masked store.
    static_assert(4 * 256 + capacity * sizeof(T) <= 203136);
    LocalTensor<T> lhs(TPosition::VECIN, 0, lanes);
    LocalTensor<T> rhs(TPosition::VECIN, 256, lanes);
    LocalTensor<T> sums(TPosition::VECCALC, 512, lanes);
    LocalTensor<T> expanded(TPosition::VECOUT, 768, capacity + lanes);
    GlobalTensor<T> left, right, result;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));
    right.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(other));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
    const uint16_t groups = (width + lanes - 1) / lanes;
    const int64_t step = GetBlockNum() * batch;
    for (int64_t first = GetBlockIdx() * batch; first < rows; first += step) {
        const uint16_t count = rows - first < batch ? static_cast<uint16_t>(rows - first) : batch;
        LoadTile(lhs, left[first], count);
        LoadTile(rhs, right[first], count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(sums, lhs, rhs, count);
        PipeBarrier<PIPE_V>();
        ExpandSums(reinterpret_cast<__ubuf__ T*>(expanded.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ T*>(sums.GetPhyAddr()), count, width, groups);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        StoreTile(result[first * width], expanded, count * width);
        if (first + step < rows) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

extern "C" __global__ __aicore__ void add_pair_rows(GM_ADDR input, GM_ADDR other, GM_ADDR output,
                                                   int64_t rows, uint32_t width, uint32_t batch,
                                                   int32_t bf16) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (bf16) {
        PairRows<bfloat16_t>(input, other, output, rows, width, batch);
    } else {
        PairRows<float>(input, other, output, rows, width, batch);
    }
}

// Three independent waves. Each wave reads two aligned 32 KiB
// operands. A completed input becomes the private output of its wave.
__simd_vf__ inline void SumIntoLeft(__ubuf__ float* lhs, __ubuf__ float* rhs,
                                    uint16_t iterations) {
    auto valid = Reg::CreateMask<float>();
    Reg::RegTensor<float> x, y, z;
    for (uint16_t j = 0; j < iterations; ++j) {
        Reg::LoadAlign(x, lhs + j * 64);
        Reg::LoadAlign(y, rhs + j * 64);
        Reg::Add(z, x, y, valid);
        Reg::StoreAlign(lhs + j * 64, z, valid);
    }
}

extern "C" __global__ __aicore__ void add_slabs(
    GM_ADDR input, GM_ADDR other, GM_ADDR output, uint32_t length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t waves = 3;
    constexpr uint32_t burst = 32768 / sizeof(float);
    constexpr uint32_t span = waves * burst;
    constexpr uint32_t pitch = span * sizeof(float) + 256;
    static_assert(pitch + span * sizeof(float) <= 203136);
    LocalTensor<float> x(TPosition::VECCALC, 0, span);
    LocalTensor<float> y(TPosition::VECCALC, pitch, span);
    GlobalTensor<float> a,b,c;
    a.SetGlobalBuffer((__gm__ float*)input);
    b.SetGlobalBuffer((__gm__ float*)other);
    a.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    c.SetGlobalBuffer((__gm__ float*)output);
    const uint32_t start = GetBlockIdx() * burst;
    const uint32_t step = GetBlockNum() * burst;
    #pragma unroll
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t p = start + i * step;
        if (p < length) {
            const uint32_t valid = length - p < burst ? length - p : burst;
            DataCopy(x[i * burst], a[p], valid);
            DataCopy(y[i * burst], b[p], valid);
            SetFlag<HardEvent::MTE2_V>(i);
        }
    }
    #pragma unroll
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t p = start + i * step;
        if (p < length) {
            const uint32_t valid = length - p < burst ? length - p : burst;
            WaitFlag<HardEvent::MTE2_V>(i);
            SumIntoLeft((__ubuf__ float*)x.GetPhyAddr() + i * burst,
                        (__ubuf__ float*)y.GetPhyAddr() + i * burst, valid / 64);
            SetFlag<HardEvent::V_MTE3>(i);
            WaitFlag<HardEvent::V_MTE3>(i);
            DataCopy(c[p], x[i * burst], valid);
        }
    }
}

// Float tensor plus a host scalar. Only aligned whole vectors enter here.
// No inter-thread reduction and no persistent state. The caller always
// allocates a disjoint GM output, while the input tile in private UB can
// be overwritten as soon as its vector has been consumed.
constexpr uint32_t ScalarVector = 256 / sizeof(float);
constexpr uint32_t ScalarCapacity = (32 * 1024) / sizeof(float);
static_assert(ScalarCapacity % ScalarVector == 0);

__simd_vf__ inline void AccumulateScalar(__ubuf__ float* tile, uint16_t vectors, float offset) {
    Reg::RegTensor<float> value, sum;
    auto active = Reg::CreateMask<float>();
    for (uint16_t v = 0; v < vectors; ++v) {
        const uint32_t i = v * ScalarVector;
        Reg::LoadAlign<float>(value, tile + i);
        Reg::Adds(sum, value, offset, active);
        Reg::StoreAlign<float>(tile + i, sum, active);
    }
}

extern "C" __global__ __aicore__ void add_scalar_vectors(
    GM_ADDR input, GM_ADDR output, uint32_t count, float scalar, float alpha) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    LocalTensor<float> tile(TPosition::VECCALC, 0, ScalarCapacity);
    DataCopy(tile, src, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const float offset = scalar * alpha;
    const uint16_t loops = static_cast<uint16_t>(count / ScalarVector);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    AccumulateScalar(reinterpret_cast<__ubuf__ float*>(tile.GetPhyAddr()), loops, offset);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, tile, count);
}


// A partial vector has no aligned GM padding contract. Both DMA lengths
// are exact, and the scalar product is computed while the input is in flight.
extern "C" __global__ __aicore__ void add_subvector(
    GM_ADDR input, GM_ADDR output, uint32_t count, float scalar, float alpha) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> x, y;
    x.SetGlobalBuffer((__gm__ float*)input);
    y.SetGlobalBuffer((__gm__ float*)output);
    LocalTensor<float> a(TPosition::VECIN, 0, 64);
    LocalTensor<float> b(TPosition::VECOUT, 256, 64);
    DataCopyExtParams bytes{1, count * 4u, 0, 0, 0};
    DataCopyPad(a, x, bytes, DataCopyPadExtParams<float>{});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const float offset = scalar * alpha;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Adds(b, a, offset, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y, b, bytes);
}
