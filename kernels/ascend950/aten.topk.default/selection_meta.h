#pragma once
#include <stdint.h>

struct SelectionMeta {
    int64_t sizes[64];
    int64_t strides[64];
    int64_t rows;
    int64_t extent;
    int64_t take;
    int64_t inner;
    int64_t axisStride;
    uint32_t dimensions;
    uint32_t width;
    uint32_t format;
    uint32_t largest;
    uint32_t sorted;
};
