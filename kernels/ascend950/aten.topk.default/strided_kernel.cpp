#include "kernel_operator.h"
#include "selection_meta.h"

using namespace AscendC;

namespace {
constexpr uint32_t capacity = 128;
constexpr uint32_t tileSize = 256;

__aicore__ inline uint64_t OrderKey(uint64_t bits, uint32_t width, uint32_t format)
{
    uint64_t sign = 1ULL << (width * 8U - 1U);
    uint64_t mask = sign | (sign - 1ULL);
    if (format == 0) {
        return bits;
    }
    if (format == 1) {
        return bits ^ sign;
    }
    uint64_t magnitude = bits & (sign - 1ULL);
    uint64_t infinity = format == 2 ? 0x7c00ULL : format == 3 ? 0x7f80ULL :
                        format == 4 ? 0x7f800000ULL : 0x7ff0000000000000ULL;
    if (magnitude > infinity) {
        return mask;
    }
    if (magnitude == 0) {
        return sign;
    }
    return bits ^ ((bits & sign) ? mask : sign);
}

__aicore__ inline bool Before(uint64_t leftKey, int64_t leftIndex, uint64_t rightKey,
                              int64_t rightIndex, uint32_t largest)
{
    if (leftKey == rightKey) {
        return leftIndex < rightIndex;
    }
    return largest ? leftKey > rightKey : leftKey < rightKey;
}

template <typename Storage>
__aicore__ inline void RunStrided(GM_ADDR input, GM_ADDR values, GM_ADDR indices,
                                  const SelectionMeta& meta)
{
    TPipe pipe;
    TBuf<QuePosition::VECCALC> keyBuffer, indexBuffer, valueBuffer, tileBuffer;
    pipe.InitBuffer(keyBuffer, capacity * sizeof(uint64_t));
    pipe.InitBuffer(indexBuffer, capacity * sizeof(int64_t));
    pipe.InitBuffer(valueBuffer, capacity * sizeof(Storage));
    pipe.InitBuffer(tileBuffer, tileSize * sizeof(Storage));
    auto keys = keyBuffer.Get<uint64_t>();
    auto positions = indexBuffer.Get<int64_t>();
    auto candidates = valueBuffer.Get<Storage>();
    auto tile = tileBuffer.Get<Storage>();
    GlobalTensor<Storage> source, destination;
    GlobalTensor<int64_t> indexOutput;
    source.SetGlobalBuffer((__gm__ Storage*)input);
    destination.SetGlobalBuffer((__gm__ Storage*)values);
    indexOutput.SetGlobalBuffer((__gm__ int64_t*)indices);
    for (int64_t row = GetBlockIdx(); row < meta.rows; row += GetBlockNum()) {
        int64_t coordinate = row;
        int64_t sourceBase = 0;
        for (int32_t dimension = static_cast<int32_t>(meta.dimensions) - 1; dimension >= 0; --dimension) {
            sourceBase += (coordinate % meta.sizes[dimension]) * meta.strides[dimension];
            coordinate /= meta.sizes[dimension];
        }
        int64_t outputBase = (row / meta.inner) * meta.take * meta.inner + row % meta.inner;
        uint64_t boundaryKey = 0;
        int64_t boundaryIndex = -1;
        for (int64_t emitted = 0; emitted < meta.take;) {
            int64_t pending = meta.take - emitted;
            uint32_t limit = pending < capacity ? static_cast<uint32_t>(pending) : capacity;
            uint32_t filled = 0;
            for (int64_t start = 0; start < meta.extent;) {
                int64_t available = meta.extent - start;
                uint32_t length = available < tileSize ? static_cast<uint32_t>(available) : tileSize;
                for (uint32_t offset = 0; offset < length; ++offset) {
                    int64_t address = sourceBase + (start + offset) * meta.axisStride;
                    tile.SetValue(offset, source.GetValue(address));
                }
                for (uint32_t offset = 0; offset < length; ++offset) {
                    int64_t position = start + offset;
                    Storage raw = tile.GetValue(offset);
                    uint64_t key = OrderKey(static_cast<uint64_t>(raw), sizeof(Storage), meta.format);
                    if (emitted && !Before(boundaryKey, boundaryIndex, key, position, meta.largest)) {
                        continue;
                    }
                    if (filled == limit && !Before(key, position, keys.GetValue(limit - 1),
                                                   positions.GetValue(limit - 1), meta.largest)) {
                        continue;
                    }
                    uint32_t slot = filled < limit ? filled : limit - 1;
                    while (slot && Before(key, position, keys.GetValue(slot - 1),
                                          positions.GetValue(slot - 1), meta.largest)) {
                        keys.SetValue(slot, keys.GetValue(slot - 1));
                        positions.SetValue(slot, positions.GetValue(slot - 1));
                        candidates.SetValue(slot, candidates.GetValue(slot - 1));
                        --slot;
                    }
                    keys.SetValue(slot, key);
                    positions.SetValue(slot, position);
                    candidates.SetValue(slot, raw);
                    if (filled < limit) {
                        ++filled;
                    }
                }
                start += length;
            }
            boundaryKey = keys.GetValue(limit - 1);
            boundaryIndex = positions.GetValue(limit - 1);
            if (meta.sorted) {
                for (uint32_t rank = 0; rank < limit; ++rank) {
                    int64_t address = outputBase + (emitted + rank) * meta.inner;
                    destination.SetValue(address, candidates.GetValue(rank));
                    indexOutput.SetValue(address, positions.GetValue(rank));
                }
            }
            emitted += limit;
        }
        if (!meta.sorted) {
            int64_t written = 0;
            for (uint32_t pass = 0; pass < 2U; ++pass) {
                for (int64_t position = 0; position < meta.extent && written < meta.take; ++position) {
                    Storage raw = source.GetValue(sourceBase + position * meta.axisStride);
                    uint64_t key = OrderKey(static_cast<uint64_t>(raw), sizeof(Storage), meta.format);
                    bool equal = key == boundaryKey;
                    bool stronger = meta.largest ? key > boundaryKey : key < boundaryKey;
                    if (pass == 0 ? stronger : equal) {
                        int64_t address = outputBase + written * meta.inner;
                        destination.SetValue(address, raw);
                        indexOutput.SetValue(address, position);
                        ++written;
                    }
                }
            }
        }
    }
}
}

extern "C" __global__ __aicore__ void select_strided(GM_ADDR input, GM_ADDR values, GM_ADDR indices,
                                                     SelectionMeta meta)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (meta.width == 1) {
        RunStrided<uint8_t>(input, values, indices, meta);
    } else if (meta.width == 2) {
        RunStrided<uint16_t>(input, values, indices, meta);
    } else if (meta.width == 4) {
        RunStrided<uint32_t>(input, values, indices, meta);
    } else {
        RunStrided<uint64_t>(input, values, indices, meta);
    }
}
