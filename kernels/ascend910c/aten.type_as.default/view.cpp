#include "kernel_operator.h"
using namespace AscendC;

enum Type { Byte, Char, Short, Int, Long, Half, Float, Double, ComplexHalf,
            ComplexFloat, ComplexDouble, Bool, BF16 = 15, U16 = 27, U32, U64 };

template<class Value>
__aicore__ inline void store(GM_ADDR output, int64_t index, int type, Value value) {
    switch (type) {
        case Byte: ((__gm__ uint8_t*)output)[index] = (int64_t)value; break;
        case Char: ((__gm__ int8_t*)output)[index] = value; break;
        case Short: ((__gm__ int16_t*)output)[index] = value; break;
        case Int: ((__gm__ int32_t*)output)[index] = value; break;
        case Long: ((__gm__ int64_t*)output)[index] = value; break;
        case Half: ((__gm__ half*)output)[index] = (half)(float)value; break;
        case Float: ((__gm__ float*)output)[index] = value; break;
        case Bool: output[index] = value != 0; break;
        case BF16: ((__gm__ bfloat16_t*)output)[index] = ToBfloat16((float)value); break;
        case U16: ((__gm__ uint16_t*)output)[index] = (int64_t)value; break;
        case U32: ((__gm__ uint32_t*)output)[index] = (int64_t)value; break;
        case U64: ((__gm__ uint64_t*)output)[index] = (int64_t)value; break;
    }
}

__aicore__ inline void convert(GM_ADDR input, GM_ADDR output, int64_t pos, int64_t index, int from, int to) {
    switch (from) {
        case Bool: case Byte: store(output,index,to,(int64_t)input[pos]); break;
        case Char: store(output,index,to,(int64_t)((__gm__ int8_t*)input)[pos]); break;
        case Short: store(output,index,to,(int64_t)((__gm__ int16_t*)input)[pos]); break;
        case Int: store(output,index,to,(int64_t)((__gm__ int32_t*)input)[pos]); break;
        case Long: store(output,index,to,((__gm__ int64_t*)input)[pos]); break;
        case Half: store(output,index,to,(float)((__gm__ half*)input)[pos]); break;
        case Float: store(output,index,to,((__gm__ float*)input)[pos]); break;
        case BF16: {
            bfloat16_t value = ((__gm__ bfloat16_t*)input)[pos];
            store(output,index,to,ToFloat(value));
            break;
        }
        case U16: store(output,index,to,(int64_t)((__gm__ uint16_t*)input)[pos]); break;
        case U32: store(output,index,to,(int64_t)((__gm__ uint32_t*)input)[pos]); break;
        case U64: {
            int64_t value = ((__gm__ int64_t*)input)[pos];
            if (value < 0 && (to == Half || to == Float || to == BF16))
                store(output,index,to,(float)(int64_t)(((uint64_t)value >> 1) | (value & 1)) * 2.0f);
            else store(output,index,to,value);
            break;
        }
    }
}

extern "C" __global__ __aicore__ void cast_view(GM_ADDR input, GM_ADDR output, GM_ADDR layout,
    int64_t size, int32_t from, int32_t to, int64_t rank, int64_t length0, int64_t stride0,
    int64_t length1, int64_t stride1, int64_t length2, int64_t stride2) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int64_t units = (size + 63) / 64;
    int64_t begin = units * GetBlockIdx() / GetBlockNum() * 64;
    int64_t end = units * (GetBlockIdx()+1) / GetBlockNum() * 64;
    auto meta = (__gm__ int64_t*)layout;
    for (int64_t index = begin; index < end && index < size; ++index) {
        int64_t pos = 0, rem = index;
        if (rank <= 3) {
            if (rank > 0) pos = rem % length0 * stride0;
            if (rank > 1) { rem /= length0; pos += rem % length1 * stride1; }
            if (rank > 2) pos += rem / length1 * stride2;
        } else {
            for (int64_t dim = 0; dim < rank; ++dim) {
                pos += rem % meta[2*dim] * meta[2*dim+1];
                rem /= meta[2*dim];
            }
        }
        convert(input, output, pos, index, from, to);
    }
}

