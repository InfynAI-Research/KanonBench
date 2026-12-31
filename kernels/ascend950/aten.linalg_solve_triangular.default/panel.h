#pragma once

#define KANON_TUNE_TILE_N 128

constexpr int panelWidth = KANON_TUNE_TILE_N;
constexpr int panelBytes(int order) {
    return 2 * sizeof(float) * (order * order + 2 * order * 128 + 128);
}
constexpr int capacityOrder(int order) {
    return panelBytes(order + 8) <= 203161 ? capacityOrder(order + 8) : order;
}
constexpr int maxOrder = capacityOrder(0);
