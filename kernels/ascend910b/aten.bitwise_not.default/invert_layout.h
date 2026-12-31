#pragma once
#include <stdint.h>
struct InvertLayout {
    int64_t axes[3 * 64];
    uint32_t rank;
    uint32_t width;
    uint32_t negative;
};
