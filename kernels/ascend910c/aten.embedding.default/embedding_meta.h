#pragma once
#include <stdint.h>

struct EmbeddingMeta {
    int64_t rows;
    int64_t rowBytes;
    int64_t rowStride;
    int64_t featureStride;
    int64_t tilesPerRow;
    int64_t sizes[64];
    int64_t strides[64];
    uint32_t rank;
    uint32_t elementBytes;
    uint32_t indexBytes;
    uint32_t contiguousIndices;
};
