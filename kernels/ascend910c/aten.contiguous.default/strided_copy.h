#pragma once
#include <stdint.h>

constexpr uint32_t StridedTileBytes = 16384;
struct StridedCopyLayout {
    int64_t sizes[64];
    int64_t strides[64];
    int64_t elements;
    uint32_t bytes;
    uint32_t rank;
    uint32_t signBits;
    uint32_t integerNegate;
};
