#pragma once
#include <stdint.h>

enum SoftmaxType : int32_t {
    SM_F32, SM_F16, SM_BF16, SM_F64, SM_I8, SM_U8, SM_I16, SM_I32, SM_I64,
    SM_BOOL, SM_U16, SM_U32, SM_U64, SM_C64, SM_C128, SM_C32
};

struct SoftmaxMeta {
    int64_t sizes[64];
    int64_t strides[64];
    int64_t rows;
    int64_t width;
    int64_t inner;
    int32_t rank;
    int32_t axis;
    int32_t sourceType;
    int32_t resultType;
};
