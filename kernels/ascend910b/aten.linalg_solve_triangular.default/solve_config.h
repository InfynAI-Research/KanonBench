#pragma once

constexpr int kVectorLanes = 256 / sizeof(float);
constexpr int kTileN = 2 * kVectorLanes;
constexpr int kCoeffCapacity = kVectorLanes * kVectorLanes;
constexpr int kPanelCapacity = kTileN * kVectorLanes;
constexpr int kCoeffBytes = kCoeffCapacity * sizeof(float);
constexpr int kPanelBytes = kPanelCapacity * sizeof(float);
