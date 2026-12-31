#pragma once

#define KANON_TUNE_TILE_BYTES 65536
#define KANON_TUNE_CORES 28

static_assert(KANON_TUNE_TILE_BYTES % 256 == 0);
static_assert(2 * KANON_TUNE_TILE_BYTES <= 203161);
static_assert(KANON_TUNE_CORES > 0 && KANON_TUNE_CORES <= 56);
