#pragma once

constexpr int kRepeatBytes = 8 * 1024;
static_assert(kRepeatBytes % 32 == 0 && kRepeatBytes / 32 <= 4095);
