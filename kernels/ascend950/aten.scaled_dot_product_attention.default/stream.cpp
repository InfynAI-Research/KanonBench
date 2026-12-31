#include "kernel_operator.h"
#include "device_exp.h"

using namespace AscendC;

namespace {
using BF = bfloat16_t;

__aicore__ inline void vectorToScalar() {
    auto event = GetTPipePtr()->FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(event);
    WaitFlag<HardEvent::V_S>(event);
}

__aicore__ inline void scalarToVector() {
    auto event = GetTPipePtr()->FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
}

__aicore__ inline void scoreRows(LocalTensor<float> logits, LocalTensor<float> scratch,
    LocalTensor<float> query, uint16_t count, uint32_t width, float scale) {
    auto scorePtr = reinterpret_cast<__ubuf__ float*>(logits.GetPhyAddr());
    auto keyPtr = reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr());
    auto queryPtr = reinterpret_cast<__ubuf__ float*>(query.GetPhyAddr());
    uint16_t panels = (width + 63) / 64;
    __VEC_SCOPE__ {
        Reg::RegTensor<float> queryReg, keyReg, product, sum, dot;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        for (uint16_t row = 0; row < count; ++row) {
            Reg::Duplicate(sum, 0.0f);
            uint32_t remaining = width;
            for (uint16_t panel = 0; panel < panels; ++panel) {
                Reg::MaskReg active = Reg::UpdateMask<float>(remaining);
                Reg::LoadAlign(queryReg, queryPtr + panel * 64);
                Reg::LoadAlign(keyReg, keyPtr + row * width + panel * 64);
                Reg::Mul(product, queryReg, keyReg, active);
                Reg::Add(sum, sum, product, full);
            }
            Reg::Reduce<ReduceType::SUM>(dot, sum, full);
            Reg::Muls(dot, dot, scale, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scorePtr + row, dot, full);
        }
    }
}

__aicore__ inline void maskScores(LocalTensor<float> logits, LocalTensor<uint8_t> mask, uint32_t count) {
    auto scorePtr = reinterpret_cast<__ubuf__ float*>(logits.GetPhyAddr());
    auto maskPtr = reinterpret_cast<__ubuf__ uint8_t*>(mask.GetPhyAddr());
    __VEC_SCOPE__ {
        Reg::RegTensor<uint8_t> bytes;
        Reg::RegTensor<float> scores, minimum;
        Reg::MaskReg allowedBytes, allowedHalf, allowedFloat;
        Reg::MaskReg active = Reg::UpdateMask<uint8_t>(count);
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::LoadAlign(bytes, maskPtr);
        Reg::LoadAlign(scores, scorePtr);
        Reg::Compares<uint8_t, CMPMODE::GT>(allowedBytes, bytes, uint8_t(0), active);
        Reg::UnPack<Reg::HighLowPart::LOWEST>(allowedHalf, allowedBytes);
        Reg::UnPack<Reg::HighLowPart::LOWEST>(allowedFloat, allowedHalf);
        Reg::Duplicate(minimum, -__builtin_inff());
        Reg::Select(scores, scores, minimum, allowedFloat);
        Reg::StoreAlign(scorePtr, scores, full);
    }
}

__aicore__ inline void maskedSoftmax(LocalTensor<float> logits, LocalTensor<float> stats,
    LocalTensor<float> accumulator, uint32_t count, uint32_t width) {
    auto scorePtr = reinterpret_cast<__ubuf__ float*>(logits.GetPhyAddr());
    auto statePtr = reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr());
    auto accPtr = reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr());
    uint16_t panels = (width + 63) / 64;
    __VEC_SCOPE__ {
        Reg::RegTensor<float> scores, oldMax, oldSum, tileMax, newMax, safeMax, safeOld;
        Reg::RegTensor<float> minimum, zero, factor, weights, tileSum, updatedSum, numerator;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::MaskReg active = Reg::UpdateMask<float>(count);
        Reg::MaskReg valid, hasState, hasMaximum;
        Reg::LoadAlign(scores, scorePtr);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(oldMax, statePtr);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(oldSum, statePtr + 8);
        Reg::Duplicate(minimum, -__builtin_inff());
        Reg::Duplicate(zero, 0.0f);
        Reg::Select(scores, scores, minimum, active);
        Reg::Compares<float, CMPMODE::GT>(valid, scores, -__builtin_inff(), full);
        Reg::Reduce<ReduceType::MAX>(tileMax, scores, full);
        Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(newMax, tileMax, full);
        Reg::Max(newMax, newMax, oldMax, full);
        Reg::Compares<float, CMPMODE::GT>(hasMaximum, newMax, -__builtin_inff(), full);
        Reg::Compares<float, CMPMODE::GT>(hasState, oldSum, 0.0f, full);
        Reg::Select(safeMax, newMax, zero, hasMaximum);
        Reg::Select(safeOld, oldMax, safeMax, hasState);
        Reg::Sub(factor, safeOld, safeMax, full);
        Reg::Exp(factor, factor, full);
        Reg::Select(scores, scores, safeMax, valid);
        Reg::Sub(weights, scores, safeMax, full);
        Reg::Exp(weights, weights, full);
        Reg::Select(weights, weights, zero, valid);
        Reg::Reduce<ReduceType::SUM>(tileSum, weights, full);
        Reg::Mul(updatedSum, oldSum, factor, full);
        Reg::Add(updatedSum, updatedSum, tileSum, full);
        Reg::StoreAlign(scorePtr, weights, full);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(statePtr, newMax, full);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(statePtr + 8, updatedSum, full);
        uint32_t remaining = width;
        for (uint16_t panel = 0; panel < panels; ++panel) {
            Reg::MaskReg features = Reg::UpdateMask<float>(remaining);
            Reg::LoadAlign(numerator, accPtr + panel * 64);
            Reg::Mul(numerator, numerator, factor, features);
            Reg::StoreAlign(accPtr + panel * 64, numerator, features);
        }
    }
}

__aicore__ inline void accumulateRows(LocalTensor<float> accumulator, LocalTensor<float> scratch,
    LocalTensor<float> weights, uint16_t count, uint32_t width) {
    auto accPtr = reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr());
    auto valuePtr = reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr());
    auto weightPtr = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr());
    uint16_t panels = (width + 63) / 64;
    __VEC_SCOPE__ {
        Reg::RegTensor<float> accReg, valueReg, weightReg, product;
        uint32_t remaining = width;
        for (uint16_t panel = 0; panel < panels; ++panel) {
            Reg::MaskReg active = Reg::UpdateMask<float>(remaining);
            Reg::LoadAlign(accReg, accPtr + panel * 64);
            for (uint16_t row = 0; row < count; ++row) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weightReg, weightPtr + row);
                Reg::LoadAlign(valueReg, valuePtr + row * width + panel * 64);
                Reg::Mul(product, valueReg, weightReg, active);
                Reg::Add(accReg, accReg, product, active);
            }
            Reg::StoreAlign(accPtr + panel * 64, accReg, active);
        }
    }
}

template <uint32_t Panels>
__aicore__ inline void groupedFullScores(__ubuf__ float* scorePtr, __ubuf__ float* keyPtr,
    __ubuf__ float* queryPtr, uint16_t count) {
    constexpr uint32_t width = Panels * 64;
    __VEC_SCOPE__ {
        Reg::RegTensor<float> query0, query1, query2, query3;
        Reg::RegTensor<float> upper0, upper1, upper2, upper3;
        Reg::RegTensor<float> keyLow, keyHigh, sum0, sum1, sum2, sum3;
        Reg::RegTensor<float> product0, product1, product2, product3;
        Reg::RegTensor<float> dot0, dot1, dot2, dot3;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::LoadAlign(query0, queryPtr);
        Reg::LoadAlign(query1, queryPtr + width);
        Reg::LoadAlign(query2, queryPtr + 2 * width);
        Reg::LoadAlign(query3, queryPtr + 3 * width);
        if constexpr (Panels == 2) {
            Reg::LoadAlign(upper0, queryPtr + 64);
            Reg::LoadAlign(upper1, queryPtr + width + 64);
            Reg::LoadAlign(upper2, queryPtr + 2 * width + 64);
            Reg::LoadAlign(upper3, queryPtr + 3 * width + 64);
        }
        for (uint16_t row = 0; row < count; ++row) {
            Reg::LoadAlign(keyLow, keyPtr + row * width);
            if constexpr (Panels == 2) {
                Reg::LoadAlign(keyHigh, keyPtr + row * width + 64);
            }
            Reg::Mul(sum0, keyLow, query0, full);
            Reg::Mul(sum1, keyLow, query1, full);
            Reg::Mul(sum2, keyLow, query2, full);
            Reg::Mul(sum3, keyLow, query3, full);
            if constexpr (Panels == 2) {
                Reg::Mul(product0, keyHigh, upper0, full);
                Reg::Mul(product1, keyHigh, upper1, full);
                Reg::Mul(product2, keyHigh, upper2, full);
                Reg::Mul(product3, keyHigh, upper3, full);
                Reg::Add(sum0, sum0, product0, full);
                Reg::Add(sum1, sum1, product1, full);
                Reg::Add(sum2, sum2, product2, full);
                Reg::Add(sum3, sum3, product3, full);
            }
            Reg::Reduce<ReduceType::SUM>(dot0, sum0, full);
            Reg::Reduce<ReduceType::SUM>(dot1, sum1, full);
            Reg::Reduce<ReduceType::SUM>(dot2, sum2, full);
            Reg::Reduce<ReduceType::SUM>(dot3, sum3, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scorePtr + row, dot0, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scorePtr + 64 + row, dot1, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scorePtr + 128 + row, dot2, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scorePtr + 192 + row, dot3, full);
        }
    }
}

__aicore__ inline void groupedScores(LocalTensor<float> logits, LocalTensor<float> keys,
    LocalTensor<float> queries, uint16_t count, uint32_t width) {
    auto scorePtr = reinterpret_cast<__ubuf__ float*>(logits.GetPhyAddr());
    auto keyPtr = reinterpret_cast<__ubuf__ float*>(keys.GetPhyAddr());
    auto queryPtr = reinterpret_cast<__ubuf__ float*>(queries.GetPhyAddr());
    if (width == 64) {
        groupedFullScores<1>(scorePtr, keyPtr, queryPtr, count);
        return;
    }
    if (width == 2 * 64) {
        groupedFullScores<2>(scorePtr, keyPtr, queryPtr, count);
        return;
    }
    uint16_t panels = (width + 63) / 64;
    __VEC_SCOPE__ {
        Reg::RegTensor<float> keyReg, query0, query1, query2, query3;
        Reg::RegTensor<float> sum0, sum1, sum2, sum3, product0, product1, product2, product3;
        Reg::RegTensor<float> dot0, dot1, dot2, dot3;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        for (uint16_t row = 0; row < count; ++row) {
            Reg::Duplicate(sum0, 0.0f);
            Reg::Duplicate(sum1, 0.0f);
            Reg::Duplicate(sum2, 0.0f);
            Reg::Duplicate(sum3, 0.0f);
            uint32_t remaining = width;
            for (uint16_t panel = 0; panel < panels; ++panel) {
                Reg::MaskReg active = Reg::UpdateMask<float>(remaining);
                Reg::LoadAlign(keyReg, keyPtr + row * width + panel * 64);
                Reg::LoadAlign(query0, queryPtr + panel * 64);
                Reg::LoadAlign(query1, queryPtr + width + panel * 64);
                Reg::LoadAlign(query2, queryPtr + 2 * width + panel * 64);
                Reg::LoadAlign(query3, queryPtr + 3 * width + panel * 64);
                Reg::Mul(product0, keyReg, query0, active);
                Reg::Mul(product1, keyReg, query1, active);
                Reg::Mul(product2, keyReg, query2, active);
                Reg::Mul(product3, keyReg, query3, active);
                Reg::Add(sum0, sum0, product0, full);
                Reg::Add(sum1, sum1, product1, full);
                Reg::Add(sum2, sum2, product2, full);
                Reg::Add(sum3, sum3, product3, full);
            }
            Reg::Reduce<ReduceType::SUM>(dot0, sum0, full);
            Reg::Reduce<ReduceType::SUM>(dot1, sum1, full);
            Reg::Reduce<ReduceType::SUM>(dot2, sum2, full);
            Reg::Reduce<ReduceType::SUM>(dot3, sum3, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scorePtr + row, dot0, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scorePtr + 64 + row, dot1, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scorePtr + 128 + row, dot2, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scorePtr + 192 + row, dot3, full);
        }
    }
}

__aicore__ inline void groupedSoftmax(LocalTensor<float> logits, LocalTensor<float> stats,
    uint32_t count, float scale) {
    auto scorePtr = reinterpret_cast<__ubuf__ float*>(logits.GetPhyAddr());
    auto statePtr = reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr());
    __VEC_SCOPE__ {
        Reg::RegTensor<float> scores, oldMax, oldSum, tileMax, newMax, minimum, zero;
        Reg::RegTensor<float> delta, factor, shifted, weights, tileSum, updatedSum;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::MaskReg active = Reg::UpdateMask<float>(count);
        Reg::Duplicate(minimum, -3.402823466e38f);
        Reg::Duplicate(zero, 0.0f);
        for (uint16_t sibling = 0; sibling < 4; ++sibling) {
            Reg::LoadAlign(scores, scorePtr + sibling * 64);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(oldMax, statePtr + sibling);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(oldSum, statePtr + 8 + sibling);
            Reg::Muls(scores, scores, scale, full);
            Reg::Select(scores, scores, minimum, active);
            Reg::Reduce<ReduceType::MAX>(tileMax, scores, full);
            Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(newMax, tileMax, full);
            Reg::Max(newMax, newMax, oldMax, full);
            Reg::Sub(delta, oldMax, newMax, full);
            Reg::Exp(factor, delta, full);
            Reg::Sub(shifted, scores, newMax, full);
            Reg::Exp(weights, shifted, full);
            Reg::Select(weights, weights, zero, active);
            Reg::Reduce<ReduceType::SUM>(tileSum, weights, full);
            Reg::Mul(updatedSum, oldSum, factor, full);
            Reg::Add(updatedSum, updatedSum, tileSum, full);
            Reg::StoreAlign(scorePtr + sibling * 64, weights, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(statePtr + sibling, newMax, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(statePtr + 8 + sibling, updatedSum, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(statePtr + 16 + sibling, factor, full);
        }
    }
}

__aicore__ inline void groupedAccumulate(LocalTensor<float> accumulator, LocalTensor<float> values,
    LocalTensor<float> weights, LocalTensor<float> stats, uint16_t count, uint32_t width) {
    auto accPtr = reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr());
    auto valuePtr = reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr());
    auto weightPtr = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr());
    auto factorPtr = reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr()) + 16;
    constexpr uint32_t panelWidth = 64;
    const uint32_t fullPanels = width / panelWidth;
    if (fullPanels == 2 && width % panelWidth == 0) {
        __VEC_SCOPE__ {
            Reg::RegTensor<float> acc0Lo, acc0Hi, acc1Lo, acc1Hi;
            Reg::RegTensor<float> acc2Lo, acc2Hi, acc3Lo, acc3Hi;
            Reg::RegTensor<float> valueLo, valueHi, factor;
            Reg::RegTensor<float> weight0, weight1, weight2, weight3;
            Reg::RegTensor<float> product0, product1, product2, product3;
            Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::LoadAlign(acc0Lo, accPtr);
            Reg::LoadAlign(acc0Hi, accPtr + panelWidth);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, factorPtr);
            Reg::Mul(acc0Lo, acc0Lo, factor, full);
            Reg::Mul(acc0Hi, acc0Hi, factor, full);
            Reg::LoadAlign(acc1Lo, accPtr + width);
            Reg::LoadAlign(acc1Hi, accPtr + width + panelWidth);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, factorPtr + 1);
            Reg::Mul(acc1Lo, acc1Lo, factor, full);
            Reg::Mul(acc1Hi, acc1Hi, factor, full);
            Reg::LoadAlign(acc2Lo, accPtr + 2 * width);
            Reg::LoadAlign(acc2Hi, accPtr + 2 * width + panelWidth);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, factorPtr + 2);
            Reg::Mul(acc2Lo, acc2Lo, factor, full);
            Reg::Mul(acc2Hi, acc2Hi, factor, full);
            Reg::LoadAlign(acc3Lo, accPtr + 3 * width);
            Reg::LoadAlign(acc3Hi, accPtr + 3 * width + panelWidth);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, factorPtr + 3);
            Reg::Mul(acc3Lo, acc3Lo, factor, full);
            Reg::Mul(acc3Hi, acc3Hi, factor, full);
            for (uint16_t row = 0; row < count; ++row) {
                Reg::LoadAlign(valueLo, valuePtr + row * width);
                Reg::LoadAlign(valueHi, valuePtr + row * width + panelWidth);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight0, weightPtr + row);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight1, weightPtr + 64 + row);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight2, weightPtr + 128 + row);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight3, weightPtr + 192 + row);
                Reg::Mul(product0, valueLo, weight0, full);
                Reg::Mul(product1, valueLo, weight1, full);
                Reg::Mul(product2, valueLo, weight2, full);
                Reg::Mul(product3, valueLo, weight3, full);
                Reg::Add(acc0Lo, acc0Lo, product0, full);
                Reg::Add(acc1Lo, acc1Lo, product1, full);
                Reg::Add(acc2Lo, acc2Lo, product2, full);
                Reg::Add(acc3Lo, acc3Lo, product3, full);
                Reg::Mul(product0, valueHi, weight0, full);
                Reg::Mul(product1, valueHi, weight1, full);
                Reg::Mul(product2, valueHi, weight2, full);
                Reg::Mul(product3, valueHi, weight3, full);
                Reg::Add(acc0Hi, acc0Hi, product0, full);
                Reg::Add(acc1Hi, acc1Hi, product1, full);
                Reg::Add(acc2Hi, acc2Hi, product2, full);
                Reg::Add(acc3Hi, acc3Hi, product3, full);
            }
            Reg::StoreAlign(accPtr, acc0Lo, full);
            Reg::StoreAlign(accPtr + panelWidth, acc0Hi, full);
            Reg::StoreAlign(accPtr + width, acc1Lo, full);
            Reg::StoreAlign(accPtr + width + panelWidth, acc1Hi, full);
            Reg::StoreAlign(accPtr + 2 * width, acc2Lo, full);
            Reg::StoreAlign(accPtr + 2 * width + panelWidth, acc2Hi, full);
            Reg::StoreAlign(accPtr + 3 * width, acc3Lo, full);
            Reg::StoreAlign(accPtr + 3 * width + panelWidth, acc3Hi, full);
        }
        return;
    }
    uint16_t panels = (width + 63) / 64;
    __VEC_SCOPE__ {
        Reg::RegTensor<float> acc0, acc1, acc2, acc3, valueReg;
        Reg::RegTensor<float> weight0, weight1, weight2, weight3;
        Reg::RegTensor<float> product0, product1, product2, product3;
        Reg::RegTensor<float> factor0, factor1, factor2, factor3;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor0, factorPtr);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor1, factorPtr + 1);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor2, factorPtr + 2);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor3, factorPtr + 3);
        uint32_t remaining = width;
        for (uint16_t panel = 0; panel < panels; ++panel) {
            Reg::MaskReg active = Reg::UpdateMask<float>(remaining);
            Reg::LoadAlign(acc0, accPtr + panel * 64);
            Reg::LoadAlign(acc1, accPtr + width + panel * 64);
            Reg::LoadAlign(acc2, accPtr + 2 * width + panel * 64);
            Reg::LoadAlign(acc3, accPtr + 3 * width + panel * 64);
            Reg::Mul(acc0, acc0, factor0, active);
            Reg::Mul(acc1, acc1, factor1, active);
            Reg::Mul(acc2, acc2, factor2, active);
            Reg::Mul(acc3, acc3, factor3, active);
            for (uint16_t row = 0; row < count; ++row) {
                Reg::LoadAlign(valueReg, valuePtr + row * width + panel * 64);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight0, weightPtr + row);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight1, weightPtr + 64 + row);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight2, weightPtr + 128 + row);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight3, weightPtr + 192 + row);
                Reg::Mul(product0, valueReg, weight0, active);
                Reg::Mul(product1, valueReg, weight1, active);
                Reg::Mul(product2, valueReg, weight2, active);
                Reg::Mul(product3, valueReg, weight3, active);
                Reg::Add(acc0, acc0, product0, active);
                Reg::Add(acc1, acc1, product1, active);
                Reg::Add(acc2, acc2, product2, active);
                Reg::Add(acc3, acc3, product3, active);
            }
            Reg::StoreAlign(accPtr + panel * 64, acc0, active);
            Reg::StoreAlign(accPtr + width + panel * 64, acc1, active);
            Reg::StoreAlign(accPtr + 2 * width + panel * 64, acc2, active);
            Reg::StoreAlign(accPtr + 3 * width + panel * 64, acc3, active);
        }
    }
}

class StreamingAttention {
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> queryQueue;
    TQue<QuePosition::VECIN, 2> keyQueue, valueQueue;
    TQue<QuePosition::VECIN, 2> maskQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> storage;
    GlobalTensor<BF> queryGM, keyGM, valueGM, outputGM;
    GlobalTensor<uint8_t> maskGM;
    GlobalTensor<float> stateGM;
    LocalTensor<float> queryFP, accumulator, scratch, logits, temporary, reduced;
    int32_t width, tile;
    int64_t valueStep;

    template <bool DenseMask = false>
    __aicore__ inline void prefetch(int64_t keyBase, int64_t valueBase, int64_t start, int32_t count,
        int64_t maskBase = 0) {
        auto keyLocal = keyQueue.AllocTensor<BF>();
        auto valueLocal = valueQueue.AllocTensor<BF>();
        DataCopy(keyLocal, keyGM[keyBase + start * width], count * width);
        if (valueStep == width) {
            DataCopy(valueLocal, valueGM[valueBase + start * width], count * width);
        } else {
            DataCopyExtParams params{uint16_t(count), uint32_t(width * 2), (valueStep - width) * 2, 0, 0};
            DataCopyPadExtParams<BF> padding{false, 0, 0, 0};
            DataCopyPad(valueLocal, valueGM[valueBase + start * valueStep], params, padding);
        }
        keyQueue.EnQue(keyLocal);
        valueQueue.EnQue(valueLocal);
        if constexpr (DenseMask) {
            auto maskLocal = maskQueue.AllocTensor<uint8_t>();
            DataCopyExtParams params{1, uint32_t(count), 0, 0, 0};
            DataCopyPadExtParams<uint8_t> padding{true, 0, uint8_t((32 - count % 32) % 32), 0};
            DataCopyPad(maskLocal, maskGM[maskBase + start], params, padding);
            maskQueue.EnQue(maskLocal);
        }
    }

    __aicore__ inline void writeResult(int64_t task, int64_t partitions, float maximum, float denominator) {
        if (partitions == 1) {
            auto output = outputQueue.AllocTensor<BF>();
            Muls(accumulator, accumulator, denominator > 0.0f ? 1.0f / denominator : 0.0f, width);
            PipeBarrier<PIPE_V>();
            Cast(output, accumulator, RoundMode::CAST_RINT, width);
            outputQueue.EnQue(output);
            output = outputQueue.DeQue<BF>();
            DataCopy(outputGM[task * width], output, width);
            outputQueue.FreeTensor(output);
        } else {
            auto state = outputQueue.AllocTensor<float>();
            Duplicate(state, 0.0f, 8);
            Adds(state[8], accumulator, 0.0f, width);
            vectorToScalar();
            state.SetValue(0, maximum);
            state.SetValue(1, denominator);
            scalarToVector();
            outputQueue.EnQue(state);
            state = outputQueue.DeQue<float>();
            DataCopy(stateGM[task * (width + 8)], state, width + 8);
            outputQueue.FreeTensor(state);
        }
    }

public:
    __aicore__ inline void init(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR output,
        GM_ADDR workspace, int32_t features, int32_t tileSize, int64_t step, int64_t partitions,
        bool grouped = false, GM_ADDR denseMask = nullptr) {
        width = features;
        tile = tileSize;
        valueStep = step;
        queryGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(query));
        keyGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(key));
        valueGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(value));
        outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(output));
        if (partitions > 1) stateGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        pipe.InitBuffer(queryQueue, 1, width * (grouped ? 8 : 2));
        pipe.InitBuffer(keyQueue, 2, tile * width * 2);
        pipe.InitBuffer(valueQueue, 2, tile * width * 2);
        if (denseMask != nullptr) {
            maskGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(denseMask));
            pipe.InitBuffer(maskQueue, 2, 256);
        }
        pipe.InitBuffer(outputQueue, 1, (width + 8) * 4);
        if (grouped) {
            const int32_t scratchFloats = tile * width + 64;
            pipe.InitBuffer(storage, (4 * width * 2 + scratchFloats + 256 + 64) * 4);
            queryFP = storage.Get<float>();
            accumulator = queryFP[4 * width];
            scratch = accumulator[4 * width];
            logits = scratch[scratchFloats];
            reduced = logits[256];
            return;
        }
        pipe.InitBuffer(storage, (320 + 320 + 8256 + 64 + 256 + 64) * 4);
        queryFP = storage.Get<float>();
        accumulator = queryFP[320];
        scratch = queryFP[640];
        logits = queryFP[8896];
        temporary = queryFP[8960];
        reduced = queryFP[9216];
    }

    __aicore__ inline void processGrouped(int64_t firstRow, int64_t part, int64_t partitions,
        int64_t keys, float scale, int64_t queryBase, int64_t queryHead, int64_t keyBase, int64_t valueBase) {
        int64_t tiles = (keys - 1) / tile + 1;
        int64_t begin = tiles * part / partitions * tile;
        int64_t end = tiles * (part + 1) / partitions * tile;
        if (end > keys) end = keys;
        auto queryLocal = queryQueue.AllocTensor<BF>();
        if (queryHead == width) {
            DataCopy(queryLocal, queryGM[queryBase], 4 * width);
        } else {
            for (int32_t sibling = 0; sibling < 4; ++sibling) {
                DataCopy(queryLocal[sibling * width], queryGM[queryBase + sibling * queryHead], width);
            }
        }
        queryQueue.EnQue(queryLocal);
        prefetch(keyBase, valueBase, begin, end - begin < tile ? end - begin : tile);
        queryLocal = queryQueue.DeQue<BF>();
        Cast(queryFP, queryLocal, RoundMode::CAST_NONE, 4 * width);
        queryQueue.FreeTensor(queryLocal);
        Duplicate(accumulator, 0.0f, 4 * width);
        Duplicate(reduced, -3.402823466e38f, 8);
        Duplicate(reduced[8], 0.0f, 16);
        for (int64_t start = begin; start < end; start += tile) {
            int32_t count = end - start < tile ? end - start : tile;
            int64_t next = start + tile;
            if (next < end) prefetch(keyBase, valueBase, next, end - next < tile ? end - next : tile);
            auto keyLocal = keyQueue.DeQue<BF>();
            PipeBarrier<PIPE_V>();
            Cast(scratch, keyLocal, RoundMode::CAST_NONE, count * width);
            keyQueue.FreeTensor(keyLocal);
            PipeBarrier<PIPE_V>();
            groupedScores(logits, scratch, queryFP, count, width);
            auto valueLocal = valueQueue.DeQue<BF>();
            PipeBarrier<PIPE_V>();
            Cast(scratch, valueLocal, RoundMode::CAST_NONE, count * width);
            valueQueue.FreeTensor(valueLocal);
            groupedSoftmax(logits, reduced, count, scale);
            PipeBarrier<PIPE_V>();
            groupedAccumulate(accumulator, scratch, logits, reduced, count, width);
        }
        vectorToScalar();
        auto groupAccumulator = accumulator;
        for (int32_t sibling = 0; sibling < 4; ++sibling) {
            accumulator = groupAccumulator[sibling * width];
            writeResult((firstRow + sibling) * partitions + part, partitions,
                reduced.GetValue(sibling), reduced.GetValue(8 + sibling));
        }
        accumulator = groupAccumulator;
    }

    template <bool DenseMask>
    __aicore__ inline void process(int64_t task, int64_t partitions, int64_t keys, float scale,
        int64_t queryBase, int64_t keyBase, int64_t valueBase, GM_ADDR mask,
        int64_t maskBase, int64_t maskStep) {
        int64_t tiles = (keys - 1) / tile + 1;
        int64_t part = task % partitions;
        int64_t begin = tiles * part / partitions * tile;
        int64_t end = tiles * (part + 1) / partitions * tile;
        if (end > keys) end = keys;
        auto queryLocal = queryQueue.AllocTensor<BF>();
        DataCopy(queryLocal, queryGM[queryBase], width);
        queryQueue.EnQue(queryLocal);
        prefetch<DenseMask>(keyBase, valueBase, begin, end - begin < tile ? end - begin : tile, maskBase);
        queryLocal = queryQueue.DeQue<BF>();
        Cast(queryFP, queryLocal, RoundMode::CAST_NONE, width);
        queryQueue.FreeTensor(queryLocal);
        Duplicate(accumulator, 0.0f, width);
        float maximum = -__builtin_inff(), denominator = 0.0f;
        if constexpr (DenseMask) {
            if (tile <= 64) {
                Duplicate(reduced, -__builtin_inff(), 8);
                Duplicate(reduced[8], 0.0f, 8);
            }
        }
        for (int64_t start = begin; start < end; start += tile) {
            int32_t count = end - start < tile ? end - start : tile;
            int64_t next = start + tile;
            if (next < end) prefetch<DenseMask>(keyBase, valueBase, next, end - next < tile ? end - next : tile, maskBase);
            auto keyLocal = keyQueue.DeQue<BF>();
            for (int32_t offset = 0; offset < count; offset += 32) {
                int32_t chunk = count - offset < 32 ? count - offset : 32;
                PipeBarrier<PIPE_V>();
                Cast(scratch, keyLocal[offset * width], RoundMode::CAST_NONE, chunk * width);
                PipeBarrier<PIPE_V>();
                scoreRows(logits[offset], scratch, queryFP, chunk, width, scale);
            }
            keyQueue.FreeTensor(keyLocal);
            if constexpr (DenseMask) {
                auto maskLocal = maskQueue.DeQue<uint8_t>();
                PipeBarrier<PIPE_V>();
                maskScores(logits, maskLocal, count);
                maskQueue.FreeTensor(maskLocal);
                if (tile <= 64) {
                    PipeBarrier<PIPE_V>();
                    maskedSoftmax(logits, reduced, accumulator, count, width);
                    auto valueLocal = valueQueue.DeQue<BF>();
                    for (int32_t offset = 0; offset < count; offset += 32) {
                        int32_t chunk = count - offset < 32 ? count - offset : 32;
                        PipeBarrier<PIPE_V>();
                        Cast(scratch, valueLocal[offset * width], RoundMode::CAST_NONE, chunk * width);
                        PipeBarrier<PIPE_V>();
                        accumulateRows(accumulator, scratch, logits[offset], chunk, width);
                    }
                    valueQueue.FreeTensor(valueLocal);
                    continue;
                }
            } else if (mask != nullptr) {
                vectorToScalar();
                for (int32_t pos = 0; pos < count; ++pos) {
                    if (!mask[maskBase + (start + pos) * maskStep]) logits.SetValue(pos, -__builtin_inff());
                }
                scalarToVector();
            }
            PipeBarrier<PIPE_V>();
            ReduceMax(reduced, logits, temporary, count, false);
            vectorToScalar();
            float tileMax = reduced.GetValue(0);
            auto valueLocal = valueQueue.DeQue<BF>();
            if (tileMax != -__builtin_inff()) {
                float newMax = tileMax > maximum ? tileMax : maximum;
                float rescale = denominator == 0.0f ? 0.0f : maximum == newMax ? 1.0f :
                    AttentionMath::exponential(reduced[8], maximum - newMax);
                maximum = newMax;
                scalarToVector();
                Adds(logits, logits, -maximum, count);
                Muls(accumulator, accumulator, rescale, width);
                PipeBarrier<PIPE_V>();
                Exp(logits, logits, count);
                PipeBarrier<PIPE_V>();
                ReduceSum(reduced, logits, temporary, count);
                for (int32_t offset = 0; offset < count; offset += 32) {
                    int32_t chunk = count - offset < 32 ? count - offset : 32;
                    PipeBarrier<PIPE_V>();
                    Cast(scratch, valueLocal[offset * width], RoundMode::CAST_NONE, chunk * width);
                    PipeBarrier<PIPE_V>();
                    accumulateRows(accumulator, scratch, logits[offset], chunk, width);
                }
                vectorToScalar();
                denominator = denominator * rescale + reduced.GetValue(0);
            }
            valueQueue.FreeTensor(valueLocal);
        }
        if constexpr (DenseMask) {
            if (tile <= 64) {
                vectorToScalar();
                maximum = reduced.GetValue(0);
                denominator = reduced.GetValue(8);
            }
        }
        PipeBarrier<PIPE_V>();
        writeResult(task, partitions, maximum, denominator);
    }
};
}

extern "C" __global__ __aicore__ void attention_stream(GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR mask, GM_ADDR output, GM_ADDR workspace, int64_t batches, int64_t heads, int64_t kvHeads,
    int64_t rows, int64_t keys, int64_t width, int64_t partitions, int tile, float scale,
    int64_t queryBatch, int64_t queryHead, int64_t queryRow, int64_t keyBatch, int64_t keyHead,
    int64_t valueBatch, int64_t valueHead, int64_t valueStep, int64_t maskBatch, int64_t maskHead,
    int64_t maskRow, int64_t maskStep) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    StreamingAttention kernel;
    const bool denseMask = rows == 1 && mask != nullptr && maskStep == 1 && valueStep == width;
    kernel.init(query, key, value, output, workspace, width, tile, valueStep, partitions, false,
        denseMask ? mask : nullptr);
    for (int64_t task = GetBlockIdx(); task < batches * heads * rows * partitions; task += GetBlockNum()) {
        int64_t linear = task / partitions;
        int64_t row = linear % rows, head = linear / rows % heads, batch = linear / rows / heads;
        int64_t kvHead = head / (heads / kvHeads);
        const int64_t queryBase = batch * queryBatch + head * queryHead + row * queryRow;
        const int64_t keyBase = batch * keyBatch + kvHead * keyHead;
        const int64_t valueBase = batch * valueBatch + kvHead * valueHead;
        const int64_t maskBase = batch * maskBatch + head * maskHead + row * maskRow;
        if (denseMask) {
            kernel.process<true>(task, partitions, keys, scale, queryBase, keyBase, valueBase, mask, maskBase, maskStep);
        } else {
            kernel.process<false>(task, partitions, keys, scale, queryBase, keyBase, valueBase, mask, maskBase, maskStep);
        }
    }
}

extern "C" __global__ __aicore__ void attention_grouped(GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR output, GM_ADDR workspace, int64_t batches, int64_t heads, int64_t kvHeads,
    int64_t keys, int64_t width, int64_t partitions, float scale, int64_t queryBatch,
    int64_t queryHead, int64_t keyBatch, int64_t keyHead, int64_t valueBatch, int64_t valueHead) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    StreamingAttention kernel;
    const int32_t tile = width % 64 == 0 && width <= 128 ? 64 : 32;
    kernel.init(query, key, value, output, workspace, width, tile, width, partitions, true);
    int64_t tasks = batches * (heads / 4) * partitions;
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        int64_t firstRow = task / partitions * 4;
        int64_t batch = firstRow / heads;
        int64_t head = firstRow % heads;
        int64_t kvHead = head / (heads / kvHeads);
        kernel.processGrouped(firstRow, task % partitions, partitions, keys, scale,
            batch * queryBatch + head * queryHead, queryHead,
            batch * keyBatch + kvHead * keyHead, batch * valueBatch + kvHead * valueHead);
    }
}

__aicore__ inline void mergeSplitStates(LocalTensor<float> local, LocalTensor<float> accumulator,
    uint32_t width, uint16_t partitions) {
    auto statePtr = reinterpret_cast<__ubuf__ float*>(local.GetPhyAddr());
    auto accPtr = reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr());
    auto maxPtr = accPtr + width;
    auto sumPtr = maxPtr + 64;
    auto factorPtr = sumPtr + 64;
    auto inversePtr = factorPtr + 64;
    uint32_t stride = width + 8;
    uint16_t panels = width / 64;
    uint32_t count = partitions;
    __VEC_SCOPE__ {
        Reg::RegTensor<float> maximum, denominator;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        for (uint16_t part = 0; part < partitions; ++part) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(maximum, statePtr + part * stride);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(denominator, statePtr + part * stride + 1);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(maxPtr + part, maximum, full);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(sumPtr + part, denominator, full);
        }
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__ {
        Reg::RegTensor<float> maxima, sums, minimum, zero, one, maximum, broadcastMax;
        Reg::RegTensor<float> factors, weighted, total, denominator, inverse;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::MaskReg active = Reg::UpdateMask<float>(count);
        Reg::MaskReg valid, hasMaximum, hasSum;
        Reg::LoadAlign(maxima, maxPtr);
        Reg::LoadAlign(sums, sumPtr);
        Reg::Duplicate(minimum, -__builtin_inff());
        Reg::Duplicate(zero, 0.0f);
        Reg::Duplicate(one, 1.0f);
        Reg::Select(sums, sums, zero, active);
        Reg::Compares<float, CMPMODE::GT>(valid, sums, 0.0f, full);
        Reg::Select(maxima, maxima, minimum, valid);
        Reg::Reduce<ReduceType::MAX>(maximum, maxima, full);
        Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(broadcastMax, maximum, full);
        Reg::Compares<float, CMPMODE::GT>(hasMaximum, broadcastMax, -__builtin_inff(), full);
        Reg::Select(broadcastMax, broadcastMax, zero, hasMaximum);
        Reg::Select(maxima, maxima, broadcastMax, valid);
        Reg::Sub(factors, maxima, broadcastMax, full);
        Reg::Exp(factors, factors, full);
        Reg::Select(factors, factors, zero, valid);
        Reg::Mul(weighted, sums, factors, full);
        Reg::Reduce<ReduceType::SUM>(total, weighted, full);
        Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(denominator, total, full);
        Reg::Compares<float, CMPMODE::GT>(hasSum, denominator, 0.0f, full);
        Reg::Select(denominator, denominator, one, hasSum);
        Reg::Div(inverse, one, denominator, full);
        Reg::Select(inverse, inverse, zero, hasSum);
        Reg::StoreAlign(factorPtr, factors, full);
        Reg::StoreAlign(inversePtr, inverse, full);
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__ {
        Reg::RegTensor<float> numerator, partial, factor, product, inverse, zero;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::MaskReg hasSum;
        Reg::LoadAlign(inverse, inversePtr);
        Reg::Duplicate(zero, 0.0f);
        Reg::Compares<float, CMPMODE::GT>(hasSum, inverse, 0.0f, full);
        for (uint16_t panel = 0; panel < panels; ++panel) {
            Reg::Duplicate(numerator, 0.0f);
            for (uint16_t part = 0; part < partitions; ++part) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor, factorPtr + part);
                Reg::LoadAlign(partial, statePtr + part * stride + 8 + panel * 64);
                Reg::Mul(product, partial, factor, full);
                Reg::Add(numerator, numerator, product, full);
            }
            Reg::Mul(numerator, numerator, inverse, full);
            Reg::Select(numerator, numerator, zero, hasSum);
            Reg::StoreAlign(accPtr + panel * 64, numerator, full);
        }
    }
}

extern "C" __global__ __aicore__ void attention_merge(GM_ADDR workspace, GM_ADDR output,
    int64_t totalRows, int64_t width, int64_t partitions) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> storage;
    GlobalTensor<float> states;
    GlobalTensor<BF> result;
    states.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(output));
    int32_t stateSize = width + 8;
    int32_t count = partitions * stateSize;
    pipe.InitBuffer(inputQueue, 1, count * 4);
    pipe.InitBuffer(outputQueue, 1, width * 2);
    bool vectorMerge = width % 64 == 0 && partitions >= 2 && partitions <= 64;
    pipe.InitBuffer(storage, vectorMerge ? (width + 4 * 64) * 4 : width * 8 + 32);
    auto accumulator = storage.Get<float>();
    auto scaled = accumulator[width];
    for (int64_t row = GetBlockIdx(); row < totalRows; row += GetBlockNum()) {
        auto local = inputQueue.AllocTensor<float>();
        DataCopy(local, states[row * count], count);
        inputQueue.EnQue(local);
        local = inputQueue.DeQue<float>();
        if (vectorMerge) {
            mergeSplitStates(local, accumulator, uint32_t(width), uint16_t(partitions));
            inputQueue.FreeTensor(local);
            auto destination = outputQueue.AllocTensor<BF>();
            PipeBarrier<PIPE_V>();
            Cast(destination, accumulator, RoundMode::CAST_RINT, int32_t(width));
            outputQueue.EnQue(destination);
            destination = outputQueue.DeQue<BF>();
            DataCopy(result[row * width], destination, width);
            outputQueue.FreeTensor(destination);
            continue;
        }
        Duplicate(accumulator, 0.0f, int32_t(width));
        vectorToScalar();
        float maximum = -__builtin_inff(), denominator = 0.0f;
        for (int32_t part = 0; part < partitions; ++part) {
            float partialMax = local.GetValue(part * stateSize);
            if (partialMax > maximum) maximum = partialMax;
        }
        for (int32_t part = 0; part < partitions; ++part) {
            int32_t base = part * stateSize;
            float partialSum = local.GetValue(base + 1);
            if (partialSum == 0.0f) continue;
            float delta = local.GetValue(base) - maximum;
            float rescale = delta == 0.0f ? 1.0f : AttentionMath::exponential(accumulator[width * 2], delta);
            denominator += partialSum * rescale;
            PipeBarrier<PIPE_V>();
            Muls(scaled, local[base + 8], rescale, int32_t(width));
            PipeBarrier<PIPE_V>();
            Add(accumulator, accumulator, scaled, int32_t(width));
        }
        inputQueue.FreeTensor(local);
        auto destination = outputQueue.AllocTensor<BF>();
        PipeBarrier<PIPE_V>();
        Muls(accumulator, accumulator, denominator > 0.0f ? 1.0f / denominator : 0.0f, int32_t(width));
        PipeBarrier<PIPE_V>();
        Cast(destination, accumulator, RoundMode::CAST_RINT, int32_t(width));
        outputQueue.EnQue(destination);
        destination = outputQueue.DeQue<BF>();
        DataCopy(result[row * width], destination, width);
        outputQueue.FreeTensor(destination);
    }
}
