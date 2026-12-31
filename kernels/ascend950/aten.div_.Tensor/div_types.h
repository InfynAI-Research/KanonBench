#pragma once
#include <stdint.h>

enum DivType : int32_t {
    DivBool, DivU8, DivI8, DivI16, DivI32, DivI64, DivF16, DivBF16,
    DivF32, DivF64, DivC16, DivC32, DivC64, DivU16, DivU32, DivU64
};

struct DivLayout {
    int64_t count;
    int32_t rank;
    int32_t lhsType;
    int32_t rhsType;
    int32_t computeType;
    int32_t flags;
    int32_t rhsBytes;
    int64_t dims[12];
};
