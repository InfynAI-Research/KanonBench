#pragma once
#include <stdint.h>

#define KANON_TUNE_TILE_M 128
#define KANON_TUNE_TILE_N 128

constexpr uint32_t TILE_M = KANON_TUNE_TILE_M;
constexpr uint32_t TILE_N = KANON_TUNE_TILE_N;
constexpr uint32_t TILE_K = 64;
static_assert((TILE_M == 64 || TILE_M == 128) && (TILE_N == 64 || TILE_N == 128));
static_assert(2 * (TILE_M + TILE_N) * TILE_K * sizeof(float) <= 524288);
static_assert(2 * TILE_M * TILE_K * sizeof(float) <= 65536);
static_assert(2 * TILE_N * TILE_K * sizeof(float) <= 65536);
static_assert(TILE_M * TILE_N * sizeof(float) <= 131072);

enum MatmulType : uint32_t {
    MM_FLOAT, MM_HALF, MM_BFLOAT, MM_DOUBLE, MM_COMPLEX, MM_COMPLEX_DOUBLE,
    MM_BYTE, MM_CHAR, MM_SHORT, MM_INT, MM_LONG, MM_COMPLEX_HALF
};

struct MatmulLayout {
    int64_t rows, cols, depth, batches;
    int64_t leftRow, leftDepth, rightDepth, rightCol;
    int64_t sizes[64], leftSteps[64], rightSteps[64];
    uint32_t rank, dtype, flags;
};
