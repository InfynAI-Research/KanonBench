#pragma once
#include <stdint.h>

struct EmbeddingMeta {
    int64_t rows;
    int64_t width;
    int64_t rowStride;
    int64_t columnStride;
    int64_t sizes[64];
    int64_t strides[64];
    int32_t rank;
    int32_t elementBytes;
    int32_t indexBytes;
};
