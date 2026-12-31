#include "kernel_operator.h"
#include "sub_dma.h"

template <typename T, bool Whole = false>
__aicore__ inline void AlignedSub(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output, uint32_t count) {
    constexpr uint32_t capacity = Whole ? 8192 : TILE;
    constexpr uint32_t tileBytes = capacity * sizeof(T);
    uint32_t start = Whole ? 0 : GetBlockIdx() * count;
    GlobalTensor<T> left, right, result;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(lhs) + start, count);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rhs) + start, count);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output) + start, count);
    LocalTensor<T> localLeft(TPosition::VECIN, 0, capacity);
    LocalTensor<T> localRight(TPosition::VECIN, tileBytes, capacity);
    LocalTensor<T> localResult(TPosition::VECOUT, 2 * tileBytes, capacity);
    DataCopy(localLeft, left, count);
    DataCopy(localRight, right, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Sub(localResult, localLeft, localRight, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(result, localResult, count);
}

// Assign contiguous, vector-granular FP32 ranges to a single wave.
// Each AIV reads its operands once, then issues one contiguous store.
__simd_vf__ inline void FloatDifference(__ubuf__ float* dst, __ubuf__ float* a,
                                       __ubuf__ float* b, uint16_t vectors) {
    auto active = Reg::CreateMask<float>();
    Reg::RegTensor<float> x, y, z;
    for (uint16_t v=0; v<vectors; ++v) {
        Reg::LoadAlign(x, a + 64 * v);
        Reg::LoadAlign(y, b + 64 * v);
        Reg::Sub(z, x, y, active);
        Reg::StoreAlign(dst + 64 * v, z, active);
    }
}

extern "C" __global__ __aicore__ void sub_whole_fp32(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 8192 / sizeof(float);
    constexpr uint32_t bytes = capacity * sizeof(float);
    constexpr uint32_t lanes = 256 / sizeof(float);
    if (count <= capacity || count % lanes) {
        AlignedSub<float, true>(lhs, rhs, output, count);
        return;
    }
    const uint32_t groups = count / lanes;
    const uint32_t cores = GetBlockNum();
    const uint32_t core = GetBlockIdx();
    const uint32_t quota = groups / cores;
    const uint32_t extra = groups % cores;
    const uint32_t first = (core * quota + (core < extra ? core : extra)) * lanes;
    const uint32_t work = quota + (core < extra);
    const uint32_t size = work * lanes;
    GlobalTensor<float> x, y, z;
    x.SetGlobalBuffer((__gm__ float*)lhs + first, size);
    y.SetGlobalBuffer((__gm__ float*)rhs + first, size);
    x.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    y.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    z.SetGlobalBuffer((__gm__ float*)output + first, size);
    LocalTensor<float> a(TPosition::VECIN, 0, capacity);
    LocalTensor<float> b(TPosition::VECIN, bytes + 256, capacity);
    LocalTensor<float> c(TPosition::VECOUT, 2 * bytes + 512, capacity);
    DataCopy(a, x, size);
    DataCopy(b, y, size);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto left = (__ubuf__ float*)a.GetPhyAddr();
    auto right = (__ubuf__ float*)b.GetPhyAddr();
    auto result = (__ubuf__ float*)c.GetPhyAddr();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    FloatDifference(result, left, right, static_cast<uint16_t>(work));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(z, c, size);
}

extern "C" __global__ __aicore__ void sub_aligned_fp32(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AlignedSub<float>(lhs, rhs, output, count);
}

// Widen, subtract and round inside one VF without scratch tensors or
// intermediate UB stores. The final masked group never writes past count.
constexpr Reg::CastTrait WidenInput = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr Reg::CastTrait NarrowResult = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

extern "C" __global__ __aicore__ void sub_aligned_bf16(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t first = GetBlockIdx() * count;
    constexpr uint32_t bytes = TILE * sizeof(bfloat16_t);
    static_assert(3 * bytes + 512 <= 203136);
    GlobalTensor<bfloat16_t> x, y, z;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(lhs)+first, count);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rhs)+first, count);
    z.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output)+first, count);
    LocalTensor<bfloat16_t> a(TPosition::VECIN, 0, TILE);
    LocalTensor<bfloat16_t> b(TPosition::VECIN, bytes + 256, TILE);
    LocalTensor<bfloat16_t> c(TPosition::VECOUT, 2 * bytes + 512, TILE);
    DataCopy(a,x,count);
    DataCopy(b,y,count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto left = reinterpret_cast<__ubuf__ bfloat16_t*>(a.GetPhyAddr());
    auto right = reinterpret_cast<__ubuf__ bfloat16_t*>(b.GetPhyAddr());
    auto result = reinterpret_cast<__ubuf__ bfloat16_t*>(c.GetPhyAddr());
    const uint16_t groups = (count + 63) / 64;
    __VEC_SCOPE__ {
        Reg::RegTensor<bfloat16_t> ax, by, cz;
        Reg::RegTensor<float> l, r, diff;
        uint32_t remain = count;
        for (uint16_t i = 0; i < groups; ++i) {
            auto mask = Reg::UpdateMask<float>(remain);
            const uint32_t p = i * 64;
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(ax, left + p);
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(by, right + p);
            Reg::Cast<float,bfloat16_t,WidenInput>(l, ax, mask);
            Reg::Cast<float,bfloat16_t,WidenInput>(r, by, mask);
            Reg::Sub(diff, l, r, mask);
            Reg::Cast<bfloat16_t,float,NarrowResult>(cz, diff, mask);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(result+p, cz, mask);
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(z,c,count);
}

template <typename T>
__aicore__ inline void DenseSub(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output,
                                int64_t numel, int64_t base, uint32_t extra) {
    constexpr uint32_t lanes = 256 / sizeof(T);
    uint32_t block = GetBlockIdx();
    int64_t start = block * base + static_cast<int64_t>(block < extra ? block : extra) * lanes;
    int64_t length = base + (block < extra ? lanes : 0);
    if (start >= numel) return;
    if (length > numel - start) length = numel - start;
    GlobalTensor<T> left, right, result;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(lhs) + start, length);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rhs) + start, length);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output) + start, length);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> storage;
    constexpr uint32_t bytes = 3 * TILE * sizeof(T) + (sizeof(T) == 2 ? 2 * TILE * sizeof(float) : 0);
    pipe.InitBuffer(storage, bytes);
    auto localLeft = storage.Get<T>();
    auto localRight = localLeft[TILE];
    auto localResult = localLeft[2 * TILE];
    for (int64_t offset = 0; offset < length; offset += TILE) {
        uint32_t count = length - offset < TILE ? static_cast<uint32_t>(length - offset) : TILE;
        if (offset != 0) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        LoadTile(localLeft, left[offset], count);
        LoadTile(localRight, right[offset], count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(T) == 2) {
            auto wideLeft = storage.Get<float>()[3 * TILE / 2];
            auto wideRight = wideLeft[TILE];
            Cast(wideLeft, localLeft, RoundMode::CAST_NONE, count);
            Cast(wideRight, localRight, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Sub(wideLeft, wideLeft, wideRight, count);
            PipeBarrier<PIPE_V>();
            Cast(localResult, wideLeft, RoundMode::CAST_RINT, count);
        } else {
            Sub(localResult, localLeft, localRight, count);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        StoreTile(result[offset], localResult, count);
    }
}

extern "C" __global__ __aicore__ void sub_fp32(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output,
                                               int64_t numel, int64_t base, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DenseSub<float>(lhs, rhs, output, numel, base, extra);
}

extern "C" __global__ __aicore__ void sub_bf16(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output,
                                               int64_t numel, int64_t base, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DenseSub<bfloat16_t>(lhs, rhs, output, numel, base, extra);
}

// Pair adjacent pitched rows. The second MTE2 transfer can overlap the
// first row's vector work; the packed operand and result stay contiguous.
extern "C" __global__ __aicore__ void sub_pitched_pair(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output,
                                                       uint32_t width, int64_t stride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 8192;
    constexpr uint32_t pairBytes = capacity * 2 * sizeof(float);
    static_assert(3 * pairBytes <= 203136);
    const int64_t first = 2 * int64_t(GetBlockIdx());
    GlobalTensor<float> x, y, z;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lhs) + first * stride);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rhs) + first * width);
    z.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + first * width);
    LocalTensor<float> a(TPosition::VECIN, 0, 2 * capacity);
    LocalTensor<float> b(TPosition::VECIN, pairBytes, 2 * capacity);
    LocalTensor<float> c(TPosition::VECOUT, 2 * pairBytes, 2 * capacity);
    DataCopy(a, x, width);
    DataCopy(b, y, width);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(a[capacity], x[stride], width);
    DataCopy(b[capacity], y[width], width);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Sub(c, a, b, width);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Sub(c[capacity], a[capacity], b[capacity], width);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(z, c, width);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(z[width], c[capacity], width);
}

extern "C" __global__ __aicore__ void sub_broadcast(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output,
                                                    int64_t rows, uint32_t width, int64_t stride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 8192;
    constexpr uint32_t maxRows = tile / 64;
    LocalTensor<float> values(TPosition::VECIN, 0, tile);
    LocalTensor<float> result(TPosition::VECOUT, 4 * tile, tile);
    LocalTensor<float> scalars(TPosition::VECIN, 8 * tile, 8 * maxRows);
    GlobalTensor<float> x, y, z;
    x.SetGlobalBuffer((__gm__ float*)lhs);
    y.SetGlobalBuffer((__gm__ float*)rhs);
    z.SetGlobalBuffer((__gm__ float*)output);
    const int64_t begin = rows * GetBlockIdx() / GetBlockNum();
    const int64_t end = rows * (GetBlockIdx() + 1) / GetBlockNum();
    const uint32_t batch = tile / width;
    for (int64_t pos = begin; pos < end; pos += batch) {
        uint16_t n = end - pos < batch ? end - pos : batch;
        // One scalar per row, padded to a UB block. No scalar GM load in the vector loop.
        DataCopyExtParams transfer{n, 4, static_cast<uint32_t>((stride - 1) * 4), 0, 0};
        DataCopyPad(scalars, x[pos * stride], transfer, DataCopyPadExtParams<float>{});
        DataCopy(values, y[pos * width], n * width);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        auto col = (__ubuf__ float*)scalars.GetPhyAddr();
        auto src = (__ubuf__ float*)values.GetPhyAddr();
        auto dst = (__ubuf__ float*)result.GetPhyAddr();
        const uint16_t spans = width / 64;
        __VEC_SCOPE__ {
            Reg::MaskReg all = Reg::CreateMask<float>();
            Reg::RegTensor<float> factor, v, diff;
            for (uint16_t row = 0; row < n; ++row) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, col + row * 8);
                for (uint16_t part = 0; part < spans; ++part) {
                    uint32_t lane = row * width + part * 64;
                    Reg::LoadAlign(v, src + lane);
                    Reg::Sub(diff, factor, v, all);
                    Reg::StoreAlign(dst + lane, diff, all);
                }
            }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(z[pos * width], result, n * width);
        if (pos + batch < end) {
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
    }
}


// Dense BF16 and alpha == 1. All three tensors fit side by side in UB.
extern "C" __global__ __aicore__ void sub_bfloat_window(
        GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 65536 / sizeof(bfloat16_t);
    constexpr uint32_t stride = 65536 + 256;
    static_assert(stride * 2 + 65536 <= 203136);
    LocalTensor<bfloat16_t> a(TPosition::VECIN, 0, capacity);
    LocalTensor<bfloat16_t> b(TPosition::VECIN, stride, capacity);
    LocalTensor<bfloat16_t> c(TPosition::VECOUT, 2 * stride, capacity);
    GlobalTensor<bfloat16_t> left, right, result;
    left.SetGlobalBuffer((__gm__ bfloat16_t*)lhs);
    right.SetGlobalBuffer((__gm__ bfloat16_t*)rhs);
    left.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    right.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    result.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    const DataCopyExtParams transfer{1, count * 2u, 0, 0, 0};
    const DataCopyPadExtParams<bfloat16_t> padding{};
    DataCopyPad(a, left, transfer, padding);
    DataCopyPad(b, right, transfer, padding);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Sub(c, a, b, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(result, c, transfer);
}
