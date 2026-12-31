#pragma once

#define KANON_TUNE_TILE_N 128

constexpr int kTileN = KANON_TUNE_TILE_N;
constexpr int kCoeffBytes = 16 * 1024;
constexpr int kPanelBytes = 32 * 1024;
constexpr int kCoeffCapacity = kCoeffBytes / sizeof(float);
constexpr int kPanelCapacity = kPanelBytes / sizeof(float);
constexpr int kVectorLanes = 256 / sizeof(float);
static_assert(kTileN == kVectorLanes || kTileN == 2 * kVectorLanes);
static_assert(2 * kCoeffBytes + 3 * kPanelBytes <= 157286);
