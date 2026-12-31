#include "kernel_operator.h"

#define KANON_TUNE_ROWS 4

using namespace AscendC;

namespace {
constexpr int32_t tileRows = KANON_TUNE_ROWS;
constexpr int32_t groupRows = 16;
constexpr int32_t vectorWidth = 64;
static_assert(tileRows == 1 || tileRows == 2 || tileRows == 4);

constexpr Reg::CastTrait widenBf16 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                      Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

__simd_callee__ inline void AccumulateRow(Reg::RegTensor<float>& accumulator,
                                         __ubuf__ bfloat16_t* source,
                                         Reg::RegTensor<float>& rhsValues, Reg::MaskReg& mask) {
    Reg::RegTensor<bfloat16_t> packed;
    Reg::RegTensor<float> values;
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(packed, source);
    Reg::Cast<float, bfloat16_t, widenBf16>(values, packed, mask);
    Reg::MulAddDst(accumulator, values, rhsValues, mask);
}

__simd_vf__ inline void ComputeFourRows(__ubuf__ bfloat16_t* input, __ubuf__ float* cached,
                                       __ubuf__ float* results, int32_t width) {
    Reg::MaskReg mask = Reg::CreateMask<float>();
    Reg::RegTensor<float> sum0, sum1, sum2, sum3, rhsValues;
    Reg::Duplicate(sum0, 0.0f);
    Reg::Duplicate(sum1, 0.0f);
    Reg::Duplicate(sum2, 0.0f);
    Reg::Duplicate(sum3, 0.0f);
    const uint16_t chunks = static_cast<uint16_t>(width / vectorWidth);
    for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
        const int32_t offset = chunk * vectorWidth;
        Reg::LoadAlign(rhsValues, cached + offset);
        AccumulateRow(sum0, input + offset, rhsValues, mask);
        AccumulateRow(sum1, input + width + offset, rhsValues, mask);
        AccumulateRow(sum2, input + 2 * width + offset, rhsValues, mask);
        AccumulateRow(sum3, input + 3 * width + offset, rhsValues, mask);
    }
    Reg::Reduce(sum0, sum0, mask);
    Reg::Reduce(sum1, sum1, mask);
    Reg::Reduce(sum2, sum2, mask);
    Reg::Reduce(sum3, sum3, mask);
    Reg::UnalignRegForStore storeState;
    Reg::StoreUnAlign(results, sum0, storeState, 1);
    Reg::StoreUnAlign(results, sum1, storeState, 1);
    Reg::StoreUnAlign(results, sum2, storeState, 1);
    Reg::StoreUnAlign(results, sum3, storeState, 1);
    Reg::StoreUnAlignPost(results, storeState, 0);
}

class DenseGemv {
    GlobalTensor<bfloat16_t> matrix, rhs, output;
    TQue<QuePosition::VECIN, 2> matrixQueue;
    TQue<QuePosition::VECIN, 1> rhsQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<QuePosition::VECCALC> rhsBuffer, productBuffer, partialBuffer, resultBuffer;
    int32_t width;

    __aicore__ inline void LoadRhs(int64_t batch) {
        auto input = rhsQueue.AllocTensor<bfloat16_t>();
        DataCopy(input, rhs[batch * width], width);
        rhsQueue.EnQue(input);
        auto ready = rhsQueue.DeQue<bfloat16_t>();
        PipeBarrier<PIPE_V>();
        Cast(rhsBuffer.Get<float>(), ready, RoundMode::CAST_NONE, static_cast<uint32_t>(width));
        rhsQueue.FreeTensor(ready);
    }

    __aicore__ inline void LoadRows(int64_t row, int32_t count) {
        auto input = matrixQueue.AllocTensor<bfloat16_t>();
        DataCopy(input, matrix[row * width], count * width);
        matrixQueue.EnQue(input);
    }

    __aicore__ inline void Compute(int32_t first, int32_t count) {
        auto input = matrixQueue.DeQue<bfloat16_t>();
        auto cached = rhsBuffer.Get<float>();
        auto results = resultBuffer.Get<float>();
        PipeBarrier<PIPE_V>();
        if (count == 4 && width % vectorWidth == 0) {
            ComputeFourRows(reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ float*>(cached.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ float*>(results.GetPhyAddr()) + first, width);
            matrixQueue.FreeTensor(input);
            return;
        }
        auto products = productBuffer.Get<float>();
        auto partials = partialBuffer.Get<float>();
        Cast(products, input, RoundMode::CAST_NONE, static_cast<uint32_t>(count * width));
        matrixQueue.FreeTensor(input);
        PipeBarrier<PIPE_V>();
        for (int32_t row = 0; row < count; ++row) {
            auto values = products[row * width];
            Mul(values, values, cached, width);
        }
        PipeBarrier<PIPE_V>();
        const int32_t full = width / vectorWidth;
        const int32_t tail = width % vectorWidth;
        for (int32_t row = 0; row < count; ++row) {
            auto values = products[row * width];
            auto sums = partials[row * vectorWidth];
            if (full != 0) {
                WholeReduceSum(sums, values, vectorWidth, full, 1, 1, 8);
            }
            if (tail != 0) {
                WholeReduceSum(sums[full], values[full * vectorWidth], tail, 1, 1, 1, 8);
            }
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(results[first], partials, full + (tail != 0), count, 1, 1, 8);
    }

    __aicore__ inline void Store(int64_t start, int32_t count) {
        auto converted = outputQueue.AllocTensor<bfloat16_t>();
        PipeBarrier<PIPE_V>();
        Cast(converted, resultBuffer.Get<float>(), RoundMode::CAST_RINT, static_cast<uint32_t>(count));
        outputQueue.EnQue(converted);
        auto ready = outputQueue.DeQue<bfloat16_t>();
        if (count == groupRows && (start & 15) == 0) {
            DataCopy(output[start], ready, groupRows);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(output[start], ready, params);
        }
        outputQueue.FreeTensor(ready);
    }

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR left, GM_ADDR right, GM_ADDR dest,
                               int64_t batches, int64_t rows, int32_t cols) {
        width = cols;
        matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(left));
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(right));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dest));
        const bool streamGroups = rows % groupRows == 0 && width % vectorWidth == 0 &&
                                  70 * width + 128 <= 203161;
        pipe.InitBuffer(matrixQueue, 2, (streamGroups ? groupRows : tileRows) * width * sizeof(bfloat16_t));
        pipe.InitBuffer(rhsQueue, 1, width * sizeof(bfloat16_t));
        pipe.InitBuffer(outputQueue, 2, groupRows * sizeof(bfloat16_t));
        pipe.InitBuffer(rhsBuffer, width * sizeof(float));
        if (!streamGroups) {
            pipe.InitBuffer(productBuffer, tileRows * width * sizeof(float));
            pipe.InitBuffer(partialBuffer, tileRows * vectorWidth * sizeof(float));
        }
        pipe.InitBuffer(resultBuffer, groupRows * sizeof(float));
        const int64_t groupsPerBatch = (rows - 1) / groupRows + 1;
        const int64_t groups = batches * groupsPerBatch;
        const int64_t cores = GetBlockNum();
        const int64_t core = GetBlockIdx();
        const int64_t base = groups / cores;
        const int64_t extra = groups % cores;
        const int64_t begin = core * base + (core < extra ? core : extra);
        const int64_t end = begin + base + (core < extra);
        int64_t previous = -1;
        if (streamGroups) {
            if (begin >= end) {
                return;
            }
            LoadRows(begin * groupRows, groupRows);
            auto cached = reinterpret_cast<__ubuf__ float*>(rhsBuffer.Get<float>().GetPhyAddr());
            auto results = reinterpret_cast<__ubuf__ float*>(resultBuffer.Get<float>().GetPhyAddr());
            for (int64_t group = begin; group < end; ++group) {
                const int64_t batch = group / groupsPerBatch;
                const int64_t start = group * groupRows;
                if (batch != previous) {
                    LoadRhs(batch);
                    previous = batch;
                }
                if (group + 1 < end) {
                    LoadRows(start + groupRows, groupRows);
                }
                auto input = matrixQueue.DeQue<bfloat16_t>();
                auto data = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
                PipeBarrier<PIPE_V>();
                ComputeFourRows(data, cached, results, width);
                ComputeFourRows(data + 4 * width, cached, results + 4, width);
                ComputeFourRows(data + 8 * width, cached, results + 8, width);
                ComputeFourRows(data + 12 * width, cached, results + 12, width);
                matrixQueue.FreeTensor(input);
                Store(start, groupRows);
            }
            return;
        }
        for (int64_t group = begin; group < end; ++group) {
            const int64_t batch = group / groupsPerBatch;
            const int64_t localRow = (group - batch * groupsPerBatch) * groupRows;
            const int64_t start = batch * rows + localRow;
            const int32_t valid = rows - localRow < groupRows ? rows - localRow : groupRows;
            if (batch != previous) {
                LoadRhs(batch);
                previous = batch;
            }
            LoadRows(start, valid < tileRows ? valid : tileRows);
            for (int32_t first = 0; first < valid; first += tileRows) {
                const int32_t next = first + tileRows;
                if (next < valid) {
                    LoadRows(start + next, valid - next < tileRows ? valid - next : tileRows);
                }
                Compute(first, valid - first < tileRows ? valid - first : tileRows);
            }
            Store(start, valid);
        }
    }
};
}

extern "C" __global__ __aicore__ void dense_gemv(GM_ADDR left, GM_ADDR right, GM_ADDR dest,
                                               int64_t batches, int64_t rows, int32_t cols) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    DenseGemv kernel;
    kernel.Run(pipe, left, right, dest, batches, rows, cols);
}

// An empty contraction has a nonempty zero result if B, M and N are
// positive. All supported real, complex and integer types encode +0 as zero bits.
extern "C" __global__ __aicore__ void empty_contract(GM_ADDR output, int64_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int64_t tile = 16384;
    GlobalTensor<uint8_t> destination;
    destination.SetGlobalBuffer(output);
    LocalTensor<int32_t> words(TPosition::VECOUT, 0, tile / 4);
    Duplicate(words, int32_t(0), int32_t(tile / 4));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    auto data = words.ReinterpretCast<uint8_t>();
    const int64_t step = GetBlockNum() * tile;
    for (int64_t start = GetBlockIdx() * tile; start < bytes; start += step) {
        uint32_t length = bytes - start < tile ? bytes - start : tile;
        DataCopyPad(destination[start], data, DataCopyExtParams{1, length, 0, 0, 0});
    }
}

namespace {
__simd_vf__ inline void DotEightRows(__ubuf__ bfloat16_t* matrix, __ubuf__ float* rhs,
                                     __ubuf__ float* destination, uint32_t width) {
    Reg::MaskReg mask = Reg::CreateMask<float>();
    Reg::RegTensor<float> sums[8];
#pragma unroll
    for (int lane = 0; lane < 8; ++lane) Reg::Duplicate(sums[lane], 0.0f, mask);
    const uint16_t chunks = static_cast<uint16_t>(width / 64);
    for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
        Reg::RegTensor<float> x;
        Reg::LoadAlign(x, rhs + chunk * 64);
#pragma unroll
        for (int lane = 0; lane < 8; ++lane) {
            AccumulateRow(sums[lane], matrix + lane * width + chunk * 64, x, mask);
        }
    }
    Reg::UnalignRegForStore state;
#pragma unroll
    for (int lane = 0; lane < 8; ++lane) {
        Reg::RegTensor<float> total;
        Reg::Reduce<Reg::ReduceType::SUM>(total, sums[lane], mask);
        Reg::StoreUnAlign(destination, total, state, 1);
    }
    Reg::StoreUnAlignPost(destination, state, 0);
}

// Keep the long contraction path at one group per read. For short
// contractions the host chooses a larger group count from the same stage budget.
template <bool Pack>
__aicore__ inline void ExecuteRing(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR result, uint32_t rowGroups,
    uint32_t width, uint32_t quota, uint32_t extra, uint32_t packet) {
    const uint32_t groups = Pack ? packet : 1;
    constexpr uint32_t stageCount = 3;
    constexpr uint32_t stageSize = 8 * 3072;
    constexpr uint32_t cacheSize = 8192;
    constexpr uint32_t resultSize = 1024;
    constexpr uint32_t cacheStart = stageCount * stageSize * 2;
    constexpr uint32_t vectorStart = cacheStart + cacheSize * 2;
    constexpr uint32_t sumsStart = vectorStart + cacheSize * 4;
    constexpr uint32_t resultStart = sumsStart + resultSize * 4 + 256;
    static_assert(resultStart + resultSize * 2 <= 203136);
    LocalTensor<bfloat16_t> staged(TPosition::VECIN, 0, stageSize * stageCount);
    LocalTensor<bfloat16_t> vectors(TPosition::VECIN, cacheStart, cacheSize);
    LocalTensor<float> converted(TPosition::VECCALC, vectorStart, cacheSize);
    LocalTensor<float> sums(TPosition::VECCALC, sumsStart, resultSize + 64);
    LocalTensor<bfloat16_t> packed(TPosition::VECOUT, resultStart, resultSize);
    const uint32_t core = GetBlockIdx();
    const uint32_t first = core * quota + (core < extra ? core : extra);
    const uint32_t jobs = quota + (core < extra);
    const uint32_t firstBatch = first / rowGroups;
    const uint32_t lastBatch = (first + jobs - 1) / rowGroups;
    const uint32_t vectorCount = (lastBatch - firstBatch + 1) * width;
    const uint32_t step = width * 8;
    GlobalTensor<bfloat16_t> left, right, output;
    left.SetGlobalBuffer((__gm__ bfloat16_t*)lhs + first * step);
    right.SetGlobalBuffer((__gm__ bfloat16_t*)rhs + firstBatch * width);
    output.SetGlobalBuffer((__gm__ bfloat16_t*)result + first * 8);
    left.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(vectors, right, vectorCount);
    SetFlag<HardEvent::MTE2_V>(stageCount);
#pragma unroll
    for (uint32_t i = 0; i < stageCount; ++i) {
        const uint32_t begin = i * groups;
        if (begin < jobs) {
            const uint32_t valid = jobs - begin < groups ? jobs - begin : groups;
            DataCopy(staged[i * stageSize], left[begin * step], valid * step);
            SetFlag<HardEvent::MTE2_V>(i);
        }
    }
    WaitFlag<HardEvent::MTE2_V>(stageCount);
    Cast(converted, vectors, RoundMode::CAST_NONE, vectorCount);
    PipeBarrier<PIPE_V>();
    auto x = (__ubuf__ float*)converted.GetPhyAddr();
    auto a = (__ubuf__ bfloat16_t*)staged.GetPhyAddr();
    auto dst = (__ubuf__ float*)sums.GetPhyAddr();
    uint32_t boundary = (firstBatch + 1) * rowGroups;
    uint32_t offset = 0;
    for (uint32_t i = 0; i * groups < jobs; ++i) {
        const uint32_t slot = i % stageCount;
        const uint32_t begin = i * groups;
        const uint32_t valid = jobs - begin < groups ? jobs - begin : groups;
        WaitFlag<HardEvent::MTE2_V>(slot);
        for (uint32_t group = 0; group < valid; ++group) {
            const uint32_t job = begin + group;
            if (first + job == boundary) {
                offset += width;
                boundary += rowGroups;
            }
            DotEightRows(a + slot * stageSize + group * step, x + offset, dst + job * 8, width);
        }
        const uint32_t next = begin + stageCount * groups;
        if (next < jobs) {
            const uint32_t count = jobs - next < groups ? jobs - next : groups;
            SetFlag<HardEvent::V_MTE2>(slot);
            WaitFlag<HardEvent::V_MTE2>(slot);
            DataCopy(staged[slot * stageSize], left[next * step], count * step);
            SetFlag<HardEvent::MTE2_V>(slot);
        }
    }
    PipeBarrier<PIPE_V>();
    Cast(packed, sums, RoundMode::CAST_RINT, jobs * 8);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if ((first | jobs) & 1) {
        DataCopyPad(output, packed, DataCopyExtParams{1, jobs * 16, 0, 0, 0});
    } else {
        DataCopy(output, packed, jobs * 8);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void batch_vector_ring(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR result, uint32_t rowGroups,
    uint32_t width, uint32_t quota, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ExecuteRing<false>(lhs, rhs, result, rowGroups, width, quota, extra, 1);
}

extern "C" __global__ __aicore__ void batch_packet_dma(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR result, uint32_t rowGroups,
    uint32_t width, uint32_t quota, uint32_t extra, uint32_t packet) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ExecuteRing<true>(lhs, rhs, result, rowGroups, width, quota, extra, packet);
}
