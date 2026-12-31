#include "kernel_operator.h"

using namespace AscendC;

namespace {
__aicore__ inline LocalTensor<int64_t> loadMaskData(TPipe& pipe, TBuf<QuePosition::VECCALC>& storage,
                                                   GM_ADDR metadata, int64_t start, int64_t rank) {
    const uint32_t words = (uint32_t)((start + 3 * rank + 3) / 4 * 4);
    pipe.InitBuffer(storage, words * sizeof(int64_t));
    auto local = storage.Get<int64_t>();
    GlobalTensor<int64_t> mapped;
    mapped.SetGlobalBuffer((__gm__ int64_t*)metadata);
    DataCopy(local, mapped, words);
    const auto event = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(event);
    WaitFlag<HardEvent::MTE2_S>(event);
    return local;
}

__aicore__ inline int64_t stridedOffset(const LocalTensor<int64_t>& dims, int64_t rank,
                                        int64_t linear, int64_t field) {
    int64_t offset = 0;
    for (int64_t axis = rank; axis > 0; --axis) {
        const int64_t base = 3 * (axis - 1);
        const int64_t size = dims.GetValue(base);
        offset += (linear % size) * dims.GetValue(base + field);
        linear /= size;
    }
    return offset;
}

__aicore__ inline void publishCount(TPipe& pipe, GM_ADDR counts, int64_t value) {
    TBuf<QuePosition::VECCALC> storage;
    pipe.InitBuffer(storage, 32);
    auto local = storage.Get<int64_t>();
    local.SetValue(0, value);
    const auto event = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(event);
    WaitFlag<HardEvent::S_MTE3>(event);
    GlobalTensor<int64_t> target;
    target.SetGlobalBuffer((__gm__ int64_t*)counts);
    DataCopy(target[GetBlockIdx() * 4], local, 4);
}

class SpanCopy {
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> queue;
    GlobalTensor<uint8_t> source;
    GlobalTensor<uint8_t> result;

public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR output) {
        pipe.InitBuffer(queue, 1, 32768);
        source.SetGlobalBuffer((__gm__ uint8_t*)input);
        result.SetGlobalBuffer((__gm__ uint8_t*)output);
    }

    __aicore__ inline void Copy(int64_t from, int64_t to, int64_t bytes) {
        while (bytes > 0) {
            const uint32_t size = bytes > 32768 ? 32768 : (uint32_t)bytes;
            DataCopyExtParams params{1, size, 0, 0, 0};
            DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
            auto buffer = queue.AllocTensor<uint8_t>();
            DataCopyPad(buffer, source[from], params, padding);
            queue.EnQue(buffer);
            auto ready = queue.DeQue<uint8_t>();
            DataCopyPad(result[to], ready, params);
            queue.FreeTensor(ready);
            from += size;
            to += size;
            bytes -= size;
        }
    }
};
}

extern "C" __global__ __aicore__ void mask_count(GM_ADDR mask, GM_ADDR metadata, GM_ADDR counts,
                                                int64_t start, int64_t rank, int64_t groups) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> storage;
    auto dims = loadMaskData(pipe, storage, metadata, start, rank)[start];
    auto flags = (__gm__ const uint8_t*)mask;
    const int64_t begin = groups * GetBlockIdx() / GetBlockNum();
    const int64_t end = groups * (GetBlockIdx() + 1) / GetBlockNum();
    int64_t count = 0;
    for (int64_t group = begin; group < end; ++group) {
        count += flags[stridedOffset(dims, rank, group, 1)] != 0;
    }
    publishCount(pipe, counts, count);
}

extern "C" __global__ __aicore__ void mask_scatter(GM_ADDR input, GM_ADDR mask, GM_ADDR metadata,
                                                  GM_ADDR counts, GM_ADDR output, int64_t start,
                                                  int64_t rank, int64_t groups, int64_t spanBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> storage;
    auto sizes = loadMaskData(pipe, storage, metadata, start, rank);
    auto dims = sizes[start];
    auto flags = (__gm__ const uint8_t*)mask;
    const int64_t begin = groups * GetBlockIdx() / GetBlockNum();
    const int64_t end = groups * (GetBlockIdx() + 1) / GetBlockNum();
    int64_t position = 0;
    for (int64_t core = 0; core < GetBlockIdx(); ++core) position += sizes.GetValue(4 * core);
    SpanCopy transfer;
    transfer.Init(pipe, input, output);
    int64_t run = 0;
    for (int64_t group = begin; group <= end; ++group) {
        if (group < end && flags[stridedOffset(dims, rank, group, 1)]) {
            ++run;
        } else if (run > 0) {
            transfer.Copy((group - run) * spanBytes, position * spanBytes, run * spanBytes);
            position += run;
            run = 0;
        }
    }
}

extern "C" __global__ __aicore__ void mask_offsets(GM_ADDR mask, GM_ADDR metadata, GM_ADDR counts,
                                                  GM_ADDR output, int64_t start, int64_t rank,
                                                  int64_t groups) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> storage;
    auto sizes = loadMaskData(pipe, storage, metadata, start, rank);
    auto dims = sizes[start];
    auto flags = (__gm__ const uint8_t*)mask;
    auto offsets = (__gm__ int64_t*)output;
    const int64_t begin = groups * GetBlockIdx() / GetBlockNum();
    const int64_t end = groups * (GetBlockIdx() + 1) / GetBlockNum();
    int64_t position = 0;
    for (int64_t core = 0; core < GetBlockIdx(); ++core) position += sizes.GetValue(4 * core);
    for (int64_t group = begin; group < end; ++group) {
        if (flags[stridedOffset(dims, rank, group, 1)]) {
            offsets[position++] = stridedOffset(dims, rank, group, 2);
        }
    }
}

extern "C" __global__ __aicore__ void generic_index(GM_ADDR input, GM_ADDR metadata, GM_ADDR output,
                                                   int64_t start, int64_t rank, int64_t operands,
                                                   int64_t elements, int64_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto dims = (__gm__ const int64_t*)metadata + start;
    auto source = (__gm__ const uint8_t*)input;
    auto result = (__gm__ uint8_t*)output;
    const int64_t block = 32 / width;
    const int64_t chunks = (elements + block - 1) / block;
    const int64_t begin = chunks * GetBlockIdx() / GetBlockNum() * block;
    const int64_t limit = chunks * (GetBlockIdx() + 1) / GetBlockNum() * block;
    const int64_t end = limit < elements ? limit : elements;
    for (int64_t linear = begin; linear < end; ++linear) {
        int64_t offset = 0;
        int64_t residual = linear;
        for (int64_t axis = rank; axis > 0; --axis) {
            const int64_t size = dims[2 * axis - 2];
            offset += (residual % size) * dims[2 * axis - 1];
            residual /= size;
        }
        auto descriptor = dims + 2 * rank;
        bool valid = true;
        for (int64_t operand = 0; operand < operands; ++operand) {
            residual = linear;
            int64_t location = 0;
            for (int64_t axis = rank; axis > 0; --axis) {
                const int64_t size = dims[2 * axis - 2];
                location += (residual % size) * descriptor[4 + axis - 1];
                residual /= size;
            }
            const int64_t kind = descriptor[1];
            int64_t index = kind == 4 ? ((__gm__ const int32_t*)descriptor[0])[location]
                                      : ((__gm__ const int64_t*)descriptor[0])[location];
            if (kind == 0) {
                offset += index;
            } else {
                const int64_t extent = descriptor[2];
                if (index < 0) index += extent;
                if (index < 0 || index >= extent) {
                    valid = false;
                    break;
                }
                offset += index * descriptor[3];
            }
            descriptor += 4 + rank;
        }
        if (!valid) continue;
        for (int64_t byte = 0; byte < width; ++byte) {
            result[linear * width + byte] = source[offset * width + byte];
        }
    }
}
