#pragma once

#define KANON_TUNE_TILE_ROWS 64
#define KANON_TUNE_TILE_COLS 128

constexpr int tileRows = KANON_TUNE_TILE_ROWS;
constexpr int tileCols = KANON_TUNE_TILE_COLS;
static_assert(tileRows > 0 && tileRows <= 64);
static_assert(tileCols == 64 || tileCols == 128);
