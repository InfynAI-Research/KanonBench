#pragma once
#include <stdint.h>

struct GeluLayout {
    uint64_t total;
    uint64_t sizes[64];
    uint64_t inputStrides[64];
    uint64_t outputStrides[64];
    uint32_t rank;
    uint32_t dtype;
    uint32_t tanhMode;
};
