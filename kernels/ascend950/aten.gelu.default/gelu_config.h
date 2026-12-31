#pragma once

#define KANON_TUNE_TILE_ELEMENTS 4096
constexpr unsigned geluShortSegment = KANON_TUNE_TILE_ELEMENTS;
static_assert(geluShortSegment > 0 && geluShortSegment % 64 == 0);

#define KANON_TUNE_ELEMENTS_PER_CORE 3584
constexpr unsigned geluDenseElementsPerCore = KANON_TUNE_ELEMENTS_PER_CORE;
static_assert(geluDenseElementsPerCore > 0 && geluDenseElementsPerCore <= geluShortSegment &&
              geluDenseElementsPerCore % 64 == 0);

#define KANON_TUNE_SEGMENT_N 2048
static_assert(KANON_TUNE_SEGMENT_N > 0 && KANON_TUNE_SEGMENT_N <= 2048 &&
              KANON_TUNE_SEGMENT_N % 64 == 0);

constexpr unsigned geluPageWords = 4096 / 2;  // BF16 elements in 4 KiB
