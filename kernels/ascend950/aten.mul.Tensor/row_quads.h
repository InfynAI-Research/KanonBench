#pragma once
#include "vector_io.h"

namespace {
constexpr uint32_t vectorLanes = 256 / sizeof(float);
constexpr uint32_t pairLanes = 2 * vectorLanes;

__aicore__ inline void scaleRowQuads(LocalTensor<float> product, LocalTensor<float> values,
                                    LocalTensor<float> factors, uint32_t first,
                                    uint32_t rows, uint32_t width) {
    auto input = reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr());
    auto output = reinterpret_cast<__ubuf__ float*>(product.GetPhyAddr());
    auto scales = reinterpret_cast<__ubuf__ float*>(factors.GetPhyAddr()) + first;
    const uint16_t quads = rows / 4;
    const uint16_t pairs = width / pairLanes;
    __VEC_SCOPE__ {
        Reg::MaskReg mask = Reg::CreateMask<float>();
        Reg::RegTensor<float> factor0, factor1, factor2, factor3;
        Reg::RegTensor<float> low0, low1, low2, low3, high0, high1, high2, high3;
        for (uint16_t quad = 0; quad < quads; ++quad) {
            uint32_t row = quad * 4;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor0, scales + row);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor1, scales + row + 1);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor2, scales + row + 2);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(factor3, scales + row + 3);
            for (uint16_t pair = 0; pair < pairs; ++pair) {
                uint32_t pos0 = row * width + pair * pairLanes;
                uint32_t pos1 = pos0 + width;
                uint32_t pos2 = pos1 + width;
                uint32_t pos3 = pos2 + width;
                Reg::LoadAlign<float>(low0, input + pos0);
                Reg::LoadAlign<float>(high0, input + pos0 + vectorLanes);
                Reg::LoadAlign<float>(low1, input + pos1);
                Reg::LoadAlign<float>(high1, input + pos1 + vectorLanes);
                Reg::Mul<float>(low0, low0, factor0, mask);
                Reg::Mul<float>(high0, high0, factor0, mask);
                Reg::LoadAlign<float>(low2, input + pos2);
                Reg::LoadAlign<float>(high2, input + pos2 + vectorLanes);
                Reg::Mul<float>(low1, low1, factor1, mask);
                Reg::Mul<float>(high1, high1, factor1, mask);
                Reg::LoadAlign<float>(low3, input + pos3);
                Reg::LoadAlign<float>(high3, input + pos3 + vectorLanes);
                Reg::StoreAlign<float>(output + pos0, low0, mask);
                Reg::StoreAlign<float>(output + pos0 + vectorLanes, high0, mask);
                Reg::Mul<float>(low2, low2, factor2, mask);
                Reg::Mul<float>(high2, high2, factor2, mask);
                Reg::StoreAlign<float>(output + pos1, low1, mask);
                Reg::StoreAlign<float>(output + pos1 + vectorLanes, high1, mask);
                Reg::Mul<float>(low3, low3, factor3, mask);
                Reg::Mul<float>(high3, high3, factor3, mask);
                Reg::StoreAlign<float>(output + pos2, low2, mask);
                Reg::StoreAlign<float>(output + pos2 + vectorLanes, high2, mask);
                Reg::StoreAlign<float>(output + pos3, low3, mask);
                Reg::StoreAlign<float>(output + pos3 + vectorLanes, high3, mask);
            }
        }
    }
}

}
