#pragma once
#include <stdint.h>

struct DoubleArgs {
    void *matrix, *rhs, *output;
    int64_t *meta;
    int64_t rank, order, columns, batches;
    int64_t rowA, colA, rowB, colB, flags, kind;
};
