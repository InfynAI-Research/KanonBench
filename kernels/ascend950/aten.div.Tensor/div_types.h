#pragma once
#include <stdint.h>

enum DivType : int32_t {
    DivBool, DivU8, DivI8, DivI16, DivI32, DivI64, DivF16, DivBF16,
    DivF32, DivF64, DivC16, DivC32, DivC64, DivU16, DivU32, DivU64
};

struct DivAxis {
    int64_t size, left, right, output;
};

struct DivLayout {
    int64_t count;
    int32_t rank, leftType, rightType, outputType;
    int32_t leftFlags, rightFlags;
    float scalarReal, scalarImag;
    DivAxis axes[4];
};
