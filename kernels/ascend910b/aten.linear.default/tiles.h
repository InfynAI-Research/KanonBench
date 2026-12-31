#pragma once
#define KANON_TUNE_TILE_N 128
#define KANON_TUNE_TILE_K 256

// One BF16 vector in L0A. One L0A transfer is a 16 by 16 cube block.
namespace LinearGemv {
constexpr int columns = 16;
constexpr int vectorBlock = 16 * 16;
constexpr int maxDepth = 64 * 1024 / 2;
}
