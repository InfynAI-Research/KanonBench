#pragma once

#define KANON_TUNE_TILE_BYTES 32768
#define KANON_TUNE_CORES 48

static_assert(KANON_TUNE_TILE_BYTES % 256 == 0);
static_assert(KANON_TUNE_TILE_BYTES > 0 && 2 * KANON_TUNE_TILE_BYTES <= 157286);
static_assert(KANON_TUNE_CORES > 0 && KANON_TUNE_CORES <= 48);
