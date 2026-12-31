#pragma once
#include <stdint.h>

// A short tile holds 32 full 16-bit vectors. Streaming tiles double that
// count and still permit 2 input, 2 output and 6 scratch regions in UB.
constexpr uint32_t kShortWords = 32u * 128u;
constexpr uint32_t kStreamWords = 2u * kShortWords;
