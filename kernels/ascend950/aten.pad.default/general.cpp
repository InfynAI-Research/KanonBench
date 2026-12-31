#include "kernel_operator.h"
using namespace AscendC;

class GeneralPad {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    GlobalTensor<int64_t> descriptor;
    int64_t rank;
    int64_t mode;

    __aicore__ inline int64_t Map(int64_t linear) {
        int64_t source = 0;
        for (int64_t axis = 0; axis < rank; ++axis) {
            const int64_t base = axis * 5;
            const int64_t extent = descriptor.GetValue(base);
            const int64_t size = descriptor.GetValue(base + 1);
            const int64_t stride = descriptor.GetValue(base + 2);
            const int64_t before = descriptor.GetValue(base + 3);
            const int64_t after = descriptor.GetValue(base + 4);
            int64_t coord = linear % extent - before;
            linear /= extent;
            if (mode == 3) {
                const int64_t first = before < 0 ? -before : 0;
                const int64_t limit = size + (after < 0 ? after : 0);
                const int64_t period = limit - first;
                if (coord < first || coord >= limit) {
                    if (period <= 0) return -1;
                    coord = (coord - first) % period;
                    if (coord < 0) coord += period;
                    coord += first;
                }
            } else if (coord < 0 || coord >= size) {
                if (mode == 0) return -1;
                if (mode == 1) coord = coord < 0 ? 0 : size - 1;
                else coord = coord < 0 ? -coord : size - 2 - (coord - size);
            }
            source += coord * stride;
        }
        return source;
    }

    template<typename Word>
    __aicore__ inline void Copy(GM_ADDR input, GM_ADDR output, int64_t count,
                                int64_t words, uint64_t fill) {
        GlobalTensor<Word> src;
        GlobalTensor<Word> dst;
        src.SetGlobalBuffer((__gm__ Word*)input);
        dst.SetGlobalBuffer((__gm__ Word*)output);
        auto local = buffer.Get<Word>();
        const int64_t chunk = 4096 / sizeof(Word) / words;
        const int64_t chunks = (count - 1) / chunk + 1;
        for (int64_t part = GetBlockIdx(); part < chunks; part += GetBlockNum()) {
            const int64_t start = part * chunk;
            const int64_t length = count - start < chunk ? count - start : chunk;
            for (int64_t index = 0; index < length; ++index) {
                const int64_t offset = Map(start + index);
                for (int64_t word = 0; word < words; ++word) {
                    Word value = word == 0 ? static_cast<Word>(fill) : 0;
                    if (offset >= 0) value = src.GetValue(offset * words + word);
                    local.SetValue(index * words + word, value);
                }
            }
            auto written = pipe.FetchEventID(HardEvent::S_MTE3);
            SetFlag<HardEvent::S_MTE3>(written);
            WaitFlag<HardEvent::S_MTE3>(written);
            DataCopyExtParams store;
            store.blockCount = 1;
            store.blockLen = length * words * sizeof(Word);
            DataCopyPad(dst[start * words], local, store);
            auto reusable = pipe.FetchEventID(HardEvent::MTE3_S);
            SetFlag<HardEvent::MTE3_S>(reusable);
            WaitFlag<HardEvent::MTE3_S>(reusable);
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR output, GM_ADDR metadata,
                              int64_t count, int64_t dimensions, int64_t paddingMode,
                              int64_t wordBytes, int64_t words, uint64_t fill) {
        descriptor.SetGlobalBuffer((__gm__ int64_t*)metadata);
        rank = dimensions;
        mode = paddingMode;
        pipe.InitBuffer(buffer, 4096);
        if (wordBytes == 1) Copy<uint8_t>(input, output, count, words, fill);
        else if (wordBytes == 2) Copy<uint16_t>(input, output, count, words, fill);
        else if (wordBytes == 4) Copy<uint32_t>(input, output, count, words, fill);
        else Copy<uint64_t>(input, output, count, words, fill);
    }
};

extern "C" __global__ __aicore__ void general_pad(GM_ADDR input, GM_ADDR output,
    GM_ADDR metadata, int64_t count, int64_t dimensions, int64_t paddingMode,
    int64_t wordBytes, int64_t words, uint64_t fill) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GeneralPad kernel;
    kernel.Run(input, output, metadata, count, dimensions, paddingMode, wordBytes, words, fill);
}

extern "C" __global__ __aicore__ void strided_rows(GM_ADDR input, GM_ADDR output,
    int64_t rows, int64_t width, int64_t expanded, int64_t rowStride,
    int64_t colStride, int64_t before, uint32_t fill) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 4096);
    auto local = buffer.Get<uint32_t>();
    GlobalTensor<uint32_t> src;
    GlobalTensor<uint32_t> dst;
    src.SetGlobalBuffer((__gm__ uint32_t*)input);
    dst.SetGlobalBuffer((__gm__ uint32_t*)output);
    const int64_t cores = GetBlockNum();
    const int64_t core = GetBlockIdx();
    const int64_t share = rows / cores;
    const int64_t extra = rows % cores;
    const int64_t begin = core * share + (core < extra ? core : extra);
    const int64_t end = begin + share + (core < extra);
    const int64_t pitch = (expanded + 7) / 8 * 8;
    const int64_t capacity = 1024 / pitch;
    const int64_t left = before > 0 ? before : 0;
    const int64_t skip = before < 0 ? -before : 0;
    const int64_t available = width - skip;
    const int64_t valid = available < expanded - left ? available : expanded - left;
    const int64_t right = expanded - left - valid;
    const bool direct = colStride == 1 && valid > 0 && left <= 7 && right <= 7 &&
                        (valid + 7) / 8 * 8 == pitch && rowStride >= valid &&
                        rowStride - valid <= 1073741823;
    for (int64_t row = begin; row < end; row += capacity) {
        const int64_t batch = end - row < capacity ? end - row : capacity;
        DataCopyExtParams store{};
        if (direct) {
            DataCopyExtParams load{};
            load.blockCount = static_cast<uint16_t>(batch);
            load.blockLen = static_cast<uint32_t>(valid * 4);
            load.srcStride = static_cast<uint32_t>((rowStride - valid) * 4);
            DataCopyPadExtParams<uint32_t> padding{};
            padding.isPad = true;
            padding.leftPadding = static_cast<uint8_t>(left);
            padding.rightPadding = static_cast<uint8_t>(right);
            padding.paddingValue = fill;
            DataCopyPad(local, src[row * rowStride + skip], load, padding);
            auto loaded = pipe.FetchEventID(HardEvent::MTE2_MTE3);
            SetFlag<HardEvent::MTE2_MTE3>(loaded);
            WaitFlag<HardEvent::MTE2_MTE3>(loaded);
            store.blockCount = static_cast<uint16_t>(batch);
            store.blockLen = static_cast<uint32_t>(expanded * 4);
        } else {
            for (int64_t r = 0; r < batch; ++r) {
                const int64_t base = (row + r) * rowStride;
                const int64_t target = r * expanded;
                for (int64_t col = 0; col < left; ++col) local.SetValue(target + col, fill);
                for (int64_t col = 0; col < valid; ++col) {
                    local.SetValue(target + left + col, src.GetValue(base + (skip + col) * colStride));
                }
                for (int64_t col = left + valid; col < expanded; ++col) local.SetValue(target + col, fill);
            }
            auto written = pipe.FetchEventID(HardEvent::S_MTE3);
            SetFlag<HardEvent::S_MTE3>(written);
            WaitFlag<HardEvent::S_MTE3>(written);
            store.blockCount = 1;
            store.blockLen = static_cast<uint32_t>(batch * expanded * 4);
        }
        DataCopyPad(dst[row * expanded], local, store);
        if (row + batch < end) {
            if (direct) {
                auto reusable = pipe.FetchEventID(HardEvent::MTE3_MTE2);
                SetFlag<HardEvent::MTE3_MTE2>(reusable);
                WaitFlag<HardEvent::MTE3_MTE2>(reusable);
            } else {
                auto reusable = pipe.FetchEventID(HardEvent::MTE3_S);
                SetFlag<HardEvent::MTE3_S>(reusable);
                WaitFlag<HardEvent::MTE3_S>(reusable);
            }
        }
    }
}
