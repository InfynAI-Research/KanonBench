#include "kernel_operator.h"

using namespace AscendC;

namespace {
struct MatmulLayout {
    __gm__ int64_t* meta;
    int64_t rows, cols, depth, batches, rank;
    int64_t strideAM, strideAK, strideBK, strideBN;
    uint32_t flags;

    __aicore__ inline void Bases(int64_t batch, int64_t& baseA, int64_t& baseB) const {
        baseA = 0;
        baseB = 0;
        for (int64_t axis = rank - 1; axis >= 0; --axis) {
            const int64_t size = meta[axis * 3];
            const int64_t index = batch % size;
            batch /= size;
            baseA += index * meta[axis * 3 + 1];
            baseB += index * meta[axis * 3 + 2];
        }
    }
};

template <typename Value, typename Accum, bool Complex = false>
__aicore__ inline void ScalarGemm(GM_ADDR left, GM_ADDR right, GM_ADDR output, const MatmulLayout& layout) {
    auto sourceA = reinterpret_cast<__gm__ Value*>(left);
    auto sourceB = reinterpret_cast<__gm__ Value*>(right);
    auto result = reinterpret_cast<__gm__ Value*>(output);
    constexpr int64_t lanes = Complex ? 2 : 1;
    const int64_t matrixSize = layout.rows * layout.cols;
    for (int64_t index = GetBlockIdx(); index < matrixSize * layout.batches; index += GetBlockNum()) {
        int64_t baseA = 0, baseB = 0;
        if (layout.depth) layout.Bases(index / matrixSize, baseA, baseB);
        baseA += (index % matrixSize / layout.cols) * layout.strideAM;
        baseB += (index % layout.cols) * layout.strideBN;
        Accum real = 0, imag = 0;
        for (int64_t inner = 0; inner < layout.depth; ++inner) {
            const int64_t posA = lanes * (baseA + inner * layout.strideAK);
            const int64_t posB = lanes * (baseB + inner * layout.strideBK);
            Accum realA, realB;
            if constexpr (AscendC::Std::is_same<Value, bfloat16_t>::value) {
                realA = AscendC::Cast(sourceA[posA]);
                realB = AscendC::Cast(sourceB[posB]);
            } else {
                realA = static_cast<Accum>(sourceA[posA]);
                realB = static_cast<Accum>(sourceB[posB]);
            }
            if (layout.flags & 1) realA = -realA;
            if (layout.flags & 2) realB = -realB;
            if constexpr (Complex) {
                Accum imagA = static_cast<Accum>(sourceA[posA + 1]);
                Accum imagB = static_cast<Accum>(sourceB[posB + 1]);
                if (bool(layout.flags & 1) != bool(layout.flags & 4)) imagA = -imagA;
                if (bool(layout.flags & 2) != bool(layout.flags & 8)) imagB = -imagB;
                real += realA * realB - imagA * imagB;
                imag += realA * imagB + imagA * realB;
            } else {
                real += realA * realB;
            }
        }
        if constexpr (AscendC::Std::is_same<Value, bfloat16_t>::value) {
            result[lanes * index] = AscendC::Cast(real);
        } else {
            result[lanes * index] = static_cast<Value>(real);
        }
        if constexpr (Complex) result[lanes * index + 1] = static_cast<Value>(imag);
    }
}

class VectorGemm {
    static constexpr uint32_t TileM = 32;
    static constexpr uint32_t TileN = 128;
    static constexpr uint32_t TileK = 64;
    TPipe pipe;
    TQue<TPosition::VECIN, 2> queueA, queueB;
    TQue<TPosition::VECOUT, 1> queueC;
    TBuf<TPosition::VECCALC> scratch;
    GlobalTensor<float> sourceA, sourceB, result;

    __aicore__ inline void ReadPanel(LocalTensor<float> local, GlobalTensor<float> source,
                                     int64_t base, int64_t rowStride, int64_t colStride,
                                     uint32_t height, uint32_t width, uint32_t pitch) {
        if (colStride == 1) {
            DataCopyExtParams transfer{1, static_cast<uint32_t>(width * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            for (uint32_t row = 0; row < height; ++row) {
                DataCopyPad(local[row * pitch], source[base + row * rowStride], transfer, pad);
            }
        } else {
            for (uint32_t row = 0; row < height; ++row) {
                for (uint32_t col = 0; col < width; ++col) {
                    local.SetValue(row * pitch + col, source.GetValue(base + row * rowStride + col * colStride));
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR left, GM_ADDR right, GM_ADDR output, const MatmulLayout& layout) {
        sourceA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(left));
        sourceB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(right));
        result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
        pipe.InitBuffer(queueA, 2, TileM * TileK * sizeof(float));
        pipe.InitBuffer(queueB, 2, TileK * TileN * sizeof(float));
        pipe.InitBuffer(queueC, 1, TileM * TileN * sizeof(float));
        pipe.InitBuffer(scratch, TileN * sizeof(float));
        auto product = scratch.Get<float>();
        const int64_t tilesN = (layout.cols + TileN - 1) / TileN;
        const int64_t perBatch = ((layout.rows + TileM - 1) / TileM) * tilesN;
        for (int64_t work = GetBlockIdx(); work < layout.batches * perBatch; work += GetBlockNum()) {
            const int64_t batch = work / perBatch;
            const int64_t row = (work % perBatch / tilesN) * TileM;
            const int64_t col = (work % tilesN) * TileN;
            const uint32_t height = layout.rows - row < TileM ? layout.rows - row : TileM;
            const uint32_t width = layout.cols - col < TileN ? layout.cols - col : TileN;
            int64_t baseA, baseB;
            layout.Bases(batch, baseA, baseB);
            baseA += row * layout.strideAM;
            baseB += col * layout.strideBN;
            auto accum = queueC.AllocTensor<float>();
            Duplicate(accum, 0.0f, height * TileN);
            PipeBarrier<PIPE_V>();
            for (int64_t offset = 0; offset < layout.depth; offset += TileK) {
                const uint32_t count = layout.depth - offset < TileK ? layout.depth - offset : TileK;
                auto panelA = queueA.AllocTensor<float>();
                auto panelB = queueB.AllocTensor<float>();
                ReadPanel(panelA, sourceA, baseA + offset * layout.strideAK, layout.strideAM,
                          layout.strideAK, height, count, TileK);
                ReadPanel(panelB, sourceB, baseB + offset * layout.strideBK, layout.strideBK,
                          layout.strideBN, count, width, TileN);
                queueA.EnQue(panelA);
                queueB.EnQue(panelB);
                auto valuesA = queueA.DeQue<float>();
                auto valuesB = queueB.DeQue<float>();
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                for (uint32_t localRow = 0; localRow < height; ++localRow) {
                    auto target = accum[localRow * TileN];
                    for (uint32_t inner = 0; inner < count; ++inner) {
                        Muls(product, valuesB[inner * TileN], valuesA.GetValue(localRow * TileK + inner), width);
                        PipeBarrier<PIPE_V>();
                        Add(target, target, product, width);
                        PipeBarrier<PIPE_V>();
                    }
                }
                if (layout.strideBN != 1) {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                }
                queueA.FreeTensor(valuesA);
                queueB.FreeTensor(valuesB);
            }
            queueC.EnQue(accum);
            auto finished = queueC.DeQue<float>();
            DataCopyExtParams store{1, static_cast<uint32_t>(width * sizeof(float)), 0, 0, 0};
            for (uint32_t localRow = 0; localRow < height; ++localRow) {
                const int64_t index = (batch * layout.rows + row + localRow) * layout.cols + col;
                DataCopyPad(result[index], finished[localRow * TileN], store);
            }
            queueC.FreeTensor(finished);
        }
    }
};
}

extern "C" __global__ __aicore__ void matmul_fallback(
    GM_ADDR left, GM_ADDR right, GM_ADDR output, GM_ADDR metadata, int64_t rows, int64_t cols,
    int64_t depth, int64_t batches, int64_t rank, int64_t strideAM, int64_t strideAK,
    int64_t strideBK, int64_t strideBN, uint32_t dtype, uint32_t flags, uint32_t elementBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (!depth) {
        const int64_t bytes = rows * cols * batches * elementBytes;
        for (int64_t index = GetBlockIdx() * 32; index < bytes; index += GetBlockNum() * 32) {
            for (uint32_t lane = 0; lane < 32 && index + lane < bytes; ++lane)
                output[index + lane] = 0;
        }
        return;
    }
    const MatmulLayout layout{reinterpret_cast<__gm__ int64_t*>(metadata), rows, cols, depth, batches, rank,
                        strideAM, strideAK, strideBK, strideBN, flags};
    switch (dtype) {
        case 0: ScalarGemm<uint8_t, uint32_t>(left, right, output, layout); break;
        case 1: ScalarGemm<int8_t, uint32_t>(left, right, output, layout); break;
        case 2: ScalarGemm<int16_t, uint32_t>(left, right, output, layout); break;
        case 3: ScalarGemm<int32_t, uint32_t>(left, right, output, layout); break;
        case 4: ScalarGemm<int64_t, uint64_t>(left, right, output, layout); break;
        case 5: ScalarGemm<half, float>(left, right, output, layout); break;
        case 6: {
            if (depth && !flags) {
                VectorGemm kernel;
                kernel.Run(left, right, output, layout);
            } else {
                ScalarGemm<float, float>(left, right, output, layout);
            }
            break;
        }
        case 8: ScalarGemm<half, float, true>(left, right, output, layout); break;
        case 9: ScalarGemm<float, float, true>(left, right, output, layout); break;
        case 15: ScalarGemm<bfloat16_t, float>(left, right, output, layout); break;
    }
}
