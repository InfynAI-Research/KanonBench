#include "kernel_operator.h"

using namespace AscendC;

template <HardEvent event>
__aicore__ inline void syncGeneral() {
    auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

extern "C" __global__ __aicore__ void pad_general(
    GM_ADDR input, GM_ADDR output, GM_ADDR metadata, int64_t elements,
    uint32_t rank, uint32_t mode, uint32_t bytes, uint64_t fillLow, uint64_t fillHigh,
    int64_t out0, int64_t size0, int64_t stride0, int64_t left0,
    int64_t out1, int64_t size1, int64_t stride1, int64_t left1,
    int64_t out2, int64_t size2, int64_t stride2, int64_t left2,
    int64_t out3, int64_t size3, int64_t stride3, int64_t left3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t small[16] = {out0, size0, stride0, left0, out1, size1, stride1, left1,
                               out2, size2, stride2, left2, out3, size3, stride3, left3};
    auto large = reinterpret_cast<__gm__ int64_t*>(metadata);
    auto source = reinterpret_cast<__gm__ uint8_t*>(input);
    GlobalTensor<uint8_t> destination;
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 4096);
    auto local = buffer.Get<uint8_t>();
    const int64_t capacity = 4096 / bytes;
    for (int64_t start = GetBlockIdx() * capacity; start < elements;
         start += GetBlockNum() * capacity) {
        if (start >= GetBlockNum() * capacity) {
            syncGeneral<HardEvent::MTE3_S>();
        }
        const uint32_t count = elements - start < capacity ? elements - start : capacity;
        for (uint32_t index = 0; index < count; ++index) {
            int64_t linear = start + index;
            int64_t offset = 0;
            bool fill = false;
            for (uint32_t axis = 0; axis < rank; ++axis) {
                const uint32_t slot = axis * 4;
                const int64_t extent = rank <= 4 ? small[slot] : large[slot];
                const int64_t size = rank <= 4 ? small[slot + 1] : large[slot + 1];
                const int64_t stride = rank <= 4 ? small[slot + 2] : large[slot + 2];
                const int64_t left = rank <= 4 ? small[slot + 3] : large[slot + 3];
                int64_t coordinate = linear % extent - left;
                linear /= extent;
                if (coordinate < 0 || coordinate >= size) {
                    if (mode == 0) {
                        fill = true;
                        break;
                    } else if (mode == 1) {
                        coordinate = coordinate < 0 ? -coordinate : 2 * (size - 1) - coordinate;
                    } else if (mode == 2) {
                        coordinate = coordinate < 0 ? 0 : size - 1;
                    } else {
                        const int64_t right = extent - size - left;
                        const int64_t first = left < 0 ? -left : 0;
                        const int64_t span = size - first + (right < 0 ? right : 0);
                        coordinate = first + ((coordinate - first) % span + span) % span;
                    }
                }
                offset += coordinate * stride;
            }
            for (uint32_t byte = 0; byte < bytes; ++byte) {
                const uint64_t word = byte < 8 ? fillLow : fillHigh;
                const uint8_t value = fill ? static_cast<uint8_t>(word >> (8 * (byte % 8)))
                                           : source[offset * bytes + byte];
                local.SetValue(index * bytes + byte, value);
            }
        }
        syncGeneral<HardEvent::S_MTE3>();
        DataCopyExtParams store{1, count * bytes, 0, 0, 0};
        DataCopyPad(destination[start * bytes], local, store);
    }
}
