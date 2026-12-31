#pragma once
#include <stdint.h>

struct NegMeta {
    uint64_t sizes[64];
    uint64_t strides[64];
    uint64_t count;
    uint64_t run;
    uint32_t rank;
    uint32_t elementBytes;
    uint32_t componentBytes;
    uint32_t flipReal;
    uint32_t flipImag;
};
