#pragma once
#include "kernel_operator.h"

using namespace AscendC;
constexpr uint32_t TILE = 4096;

template <typename T>
__aicore__ inline void LoadTile(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    if (count % (32 / sizeof(T)) == 0 && (reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 31) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, params, pad);
    }
}

template <typename T>
__aicore__ inline void StoreTile(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count) {
    if (count % (32 / sizeof(T)) == 0 && (reinterpret_cast<uint64_t>(dst.GetPhyAddr()) & 31) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, params);
    }
}

