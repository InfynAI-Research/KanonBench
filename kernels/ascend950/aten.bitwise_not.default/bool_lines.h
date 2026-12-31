#pragma once
#include <stdint.h>

// The scalar kernel privately owns at most two aligned cache lines.
constexpr uint32_t boolLineBytes = 64;
constexpr uint32_t boolCoreBytes = 2 * boolLineBytes;
