#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void small_sum(GM_ADDR input, GM_ADDR output,
                                                   uint64_t outer, uint64_t rows, uint64_t inner) {
    GlobalTensor<float> src, dst;
    if (rows) src.SetGlobalBuffer((__gm__ float*)input);
    dst.SetGlobalBuffer((__gm__ float*)output);
    for (uint64_t o = 0; o < outer; ++o) {
        for (uint64_t c = 0; c < inner; ++c) {
            const uint64_t base = o * rows * inner + c;
            float acc = rows ? src.GetValue(base) : 0.0f;
            for (uint64_t r = 1; r < rows; ++r) acc += src.GetValue(base + r * inner);
            dst.SetValue(o * inner + c, acc);
        }
    }
}

template<class T, bool Narrow>
__aicore__ inline void columns(GM_ADDR input, GM_ADDR output, uint64_t outer, uint64_t rows, uint64_t width) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, 32768 + 256 + (Narrow ? 16384 : 0));
    auto values = scratch.Get<float>();
    auto acc = values[8192];
    auto raw = scratch.Get<T>();
    if constexpr (Narrow) raw = scratch.Get<T>()[33024 / sizeof(T)];
    GlobalTensor<T> src, dst;
    if (rows) src.SetGlobalBuffer((__gm__ T*)input);
    dst.SetGlobalBuffer((__gm__ T*)output);
    const uint64_t tiles = 1 + (width - 1) / 64;
    const uint64_t jobs = outer * tiles;
    constexpr int align = 32 / sizeof(T);
    for (uint64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
        const uint64_t o = job / tiles;
        const uint64_t col = (job - o * tiles) * 64;
        const int n = width - col < 64 ? int(width - col) : 64;
        const int pitch = (n + align - 1) / align * align;
        const uint32_t bytes = n * sizeof(T);
        if (!rows) Duplicate(acc, 0.0f, pitch);
        for (uint64_t first = 0; first < rows; first += 128) {
            const int count = rows - first < 128 ? int(rows - first) : 128;
            const uint64_t base = (o * rows + first) * width + col;
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            if (width - n <= uint64_t(0xffffffffU) / sizeof(T)) {
                DataCopyExtParams p{uint16_t(count), bytes, uint32_t((width - n) * sizeof(T)), 0, 0};
                DataCopyPad(raw, src[base], p, pad);
            } else {
                DataCopyExtParams p{1, bytes, 0, 0, 0};
                for (int r = 0; r < count; ++r) DataCopyPad(raw[r * pitch], src[base + r * width], p, pad);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (Narrow) {
                Cast(values, raw, RoundMode::CAST_NONE, count * pitch);
                PipeBarrier<PIPE_V>();
            }
            for (int live = count; live > 1; live = (live + 1) / 2) {
                const int split = (live + 1) / 2;
                Add(values, values, values[split * pitch], (live - split) * pitch);
                PipeBarrier<PIPE_V>();
            }
            if (first) Add(acc, acc, values, pitch);
            else DataCopy(acc, values, pitch);
            PipeBarrier<PIPE_V>();
            if (rows - first > 128) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }
        if constexpr (Narrow) {
            PipeBarrier<PIPE_V>();
            Cast(raw, acc, RoundMode::CAST_RINT, pitch);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams out{1, bytes, 0, 0, 0};
        if constexpr (Narrow) DataCopyPad(dst[o * width + col], raw, out);
        else DataCopyPad(dst[o * width + col], acc, out);
        if (job + GetBlockNum() < jobs) PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void mid_fp(GM_ADDR input, GM_ADDR output, uint64_t outer, uint64_t rows, uint64_t width) { columns<float,false>(input,output,outer,rows,width); }
extern "C" __global__ __aicore__ void mid_bf(GM_ADDR input, GM_ADDR output, uint64_t outer, uint64_t rows, uint64_t width) { columns<bfloat16_t,true>(input,output,outer,rows,width); }
extern "C" __global__ __aicore__ void row_sum(GM_ADDR input, GM_ADDR output, uint64_t rows, int width) {
    TPipe pipe; TBuf<TPosition::VECCALC> scratch; pipe.InitBuffer(scratch, (8192+4096+64)*4);
    auto values=scratch.Get<float>(); auto halves=values[8192]; auto sums=values[12288];
    GlobalTensor<float> src,dst; src.SetGlobalBuffer((__gm__ float*)input); dst.SetGlobalBuffer((__gm__ float*)output);
    const int capacity = (8192 / width / 8) * 8;
    const int limit = capacity < 64 ? capacity : 64;
    const uint64_t share = 1 + (rows - 1) / GetBlockNum();
    const int tile = share < uint64_t(limit) ? (int(share) + 7) / 8 * 8 : limit;
    const uint8_t stride = uint8_t(width / 8);
    const uint64_t step = GetBlockNum() * tile;
    for (uint64_t start=GetBlockIdx()*tile; start<rows; start+=step) {
        int count=rows-start<uint64_t(tile)?int(rows-start):tile;
        DataCopy(values,src[start*width],count*width);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        auto folded = values;
        for (int offset=64; offset<width; offset+=64) {
            const uint8_t leftStride = offset == 64 ? stride : uint8_t(8);
            Add(halves,folded,values[offset],uint64_t(64),uint8_t(count),{1,1,1,8,leftStride,stride});
            PipeBarrier<PIPE_V>();
            folded = halves;
        }
        WholeReduceSum(sums,folded,64,count,1,1,8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams out{1,uint32_t(count*4),0,0,0};
        DataCopyPad(dst[start],sums,out);
        if (start + step < rows) PipeBarrier<PIPE_ALL>();
    }
}
extern "C" void launch_sum(int mode,int blocks,void* stream,void* input,void* output,int rows,int width) {
    auto src=(uint8_t*)input; auto dst=(uint8_t*)output;
    const int ib = mode & 63;
    const int rb = (mode >> 6) & 63;
    const uint64_t packed = (uint64_t(uint32_t(width)) << 32) | uint32_t(rows);
    const uint64_t ih = uint64_t(1) << ib;
    const uint64_t rh = uint64_t(1) << rb;
    const uint64_t inner = ih | (packed & (ih - 1));
    const uint64_t extent = (mode & (1 << 13)) ? 0 : (rh | ((packed >> ib) & (rh - 1)));
    const uint64_t outer = packed >> (ib + rb);
    if (mode & (1 << 14)) small_sum<<<blocks,nullptr,stream>>>(src,dst,outer,extent,inner);
    else if (mode & (1 << 15)) row_sum<<<blocks,nullptr,stream>>>(src,dst,outer,int(extent));
    else if (mode & (1 << 12)) mid_bf<<<blocks,nullptr,stream>>>(src,dst,outer,extent,inner);
    else mid_fp<<<blocks,nullptr,stream>>>(src,dst,outer,extent,inner);
}
