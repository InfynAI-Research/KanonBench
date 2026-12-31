#include "kernel_operator.h"

using namespace AscendC;

namespace {
enum Type : int32_t {
    Byte = 0, Char = 1, Short = 2, Int = 3, Long = 4, Half = 5, Float = 6,
    Double = 7, ComplexHalf = 8, ComplexFloat = 9, ComplexDouble = 10,
    Bool = 11, BFloat = 15, UInt16 = 27, UInt32 = 28, UInt64 = 29
};

struct ScanLayout {
    int64_t lines, scan, inner, stride, axes;
    int64_t pairs[8];
    __gm__ int64_t* extra;

    __aicore__ inline int64_t Offset(int64_t line, int64_t logical) const {
        if (axes < 0) return logical;
        int64_t offset = 0;
        for (int64_t axis = 0; axis < axes; ++axis) {
            int64_t size = axes > 4 ? extra[2 * axis] : pairs[2 * axis];
            int64_t step = axes > 4 ? extra[2 * axis + 1] : pairs[2 * axis + 1];
            offset += (line % size) * step;
            line /= size;
        }
        return offset;
    }
};

template<class Value>
__aicore__ inline Value Read(GM_ADDR src, int64_t pos, int32_t type) {
    switch (type) {
        case Bool: case Byte: return static_cast<int32_t>(reinterpret_cast<__gm__ uint8_t*>(src)[pos]);
        case Char: return reinterpret_cast<__gm__ int8_t*>(src)[pos];
        case Short: return reinterpret_cast<__gm__ int16_t*>(src)[pos];
        case Int: return reinterpret_cast<__gm__ int32_t*>(src)[pos];
        case Long: return reinterpret_cast<__gm__ int64_t*>(src)[pos];
        case UInt16: return static_cast<int32_t>(reinterpret_cast<__gm__ uint16_t*>(src)[pos]);
        case UInt32: return static_cast<int64_t>(reinterpret_cast<__gm__ uint32_t*>(src)[pos]);
        case UInt64: {
            uint64_t raw = reinterpret_cast<__gm__ uint64_t*>(src)[pos];
            if constexpr (__is_same(Value, int64_t)) {
                return static_cast<int64_t>(raw);
            } else {
                if (raw >> 63) {
                    int64_t rounded = static_cast<int64_t>((raw >> 1) | (raw & 1));
                    return static_cast<Value>(rounded) * Value(2);
                }
                return static_cast<int64_t>(raw);
            }
        }
        case Half: return static_cast<float>(reinterpret_cast<__gm__ half*>(src)[pos]);
        case BFloat: {
            bfloat16_t value = reinterpret_cast<__gm__ bfloat16_t*>(src)[pos];
            return ToFloat(value);
        }
        default: return reinterpret_cast<__gm__ float*>(src)[pos];
    }
}

template<HardEvent event>
__aicore__ inline void Sync(TPipe& pipe) {
    auto id = pipe.FetchEventID(event);
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

template<class Store, class Acc, int32_t kind>
__aicore__ inline void ScanLines(TPipe& pipe, LocalTensor<uint8_t> scratch, GM_ADDR src,
                                 GM_ADDR dst, const ScanLayout& layout, int32_t sourceType) {
    constexpr int32_t chunk = 256;
    constexpr int32_t components = kind >= ComplexHalf && kind <= ComplexDouble ? 2 : 1;
    constexpr int32_t bytes = sizeof(Store) * components;
    bool complexInput = sourceType >= ComplexHalf && sourceType <= ComplexDouble;
    int32_t scalarType = complexInput ? sourceType - 3 : sourceType;
    auto local = scratch.ReinterpretCast<Store>();
    GlobalTensor<uint8_t> target;
    target.SetGlobalBuffer(dst);
    for (int64_t line = GetBlockIdx(); line < layout.lines; line += GetBlockNum()) {
        int64_t logical = line / layout.inner * layout.scan * layout.inner + line % layout.inner;
        int64_t physical = layout.Offset(line, logical);
        Acc sums[components] = {};
        for (int64_t start = 0; start < layout.scan;) {
            uint32_t count = layout.scan - start < chunk ? layout.scan - start : chunk;
            bool packed = layout.inner == 1;
            uint32_t pitch = packed ? components : 32 / sizeof(Store);
            for (uint32_t index = 0; index < count; ++index) {
                int64_t pos = physical + (start + index) * layout.stride;
                for (int32_t part = 0; part < components; ++part) {
                    Acc value = 0;
                    if constexpr (__is_same(Acc, uint64_t)) {
                        value = static_cast<uint64_t>(Read<int64_t>(src, complexInput ? 2 * pos : pos, scalarType));
                    } else if (complexInput) {
                        value = Read<Acc>(src, 2 * pos + part, scalarType);
                    } else if (!part) {
                        value = Read<Acc>(src, pos, scalarType);
                    }
                    if constexpr (kind == Half || kind == ComplexHalf) {
                        value = static_cast<float>(static_cast<half>(value));
                    } else if constexpr (kind == BFloat) {
                        value = ToFloat(ToBfloat16(value));
                    }
                    if constexpr (kind == Bool) {
                        if (value != 0.0f) sums[part] = 1.0f;
                    } else {
                        sums[part] += value;
                    }
                    if constexpr (kind == Bool) {
                        local.SetValue(index * pitch + part, sums[part] != 0 ? 1 : 0);
                    } else if constexpr (kind == BFloat) {
                        local.SetValue(index * pitch + part, ToBfloat16(sums[part]));
                    } else {
                        local.SetValue(index * pitch + part, static_cast<Store>(sums[part]));
                    }
                }
            }
            Sync<HardEvent::S_MTE3>(pipe);
            int64_t offset = (logical + start * layout.inner) * bytes;
            int64_t gap = (layout.inner - 1) * bytes;
            if (packed) {
                DataCopyPad(target[offset], scratch, DataCopyExtParams(1, count * bytes, 0, 0, 0));
            } else if (gap <= 0x7fffffffLL) {
                DataCopyPad(target[offset], scratch, DataCopyExtParams(count, bytes, 0, gap, 0));
            } else {
                for (uint32_t index = 0; index < count; ++index) {
                    DataCopyPad(target[offset + index * layout.inner * bytes], scratch[index * 32],
                                DataCopyExtParams(1, bytes, 0, 0, 0));
                }
            }
            Sync<HardEvent::MTE3_S>(pipe);
            start += count;
        }
    }
}
}

extern "C" __global__ __aicore__ void typed_scan(GM_ADDR src, GM_ADDR dst, GM_ADDR metadata, int64_t lines, int64_t scan, int64_t inner, int64_t stride, int64_t axes, int64_t size0, int64_t step0, int64_t size1, int64_t step1, int64_t size2, int64_t step2, int64_t size3, int64_t step3, int32_t sourceType, int32_t resultType) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 256 * 32);
    auto scratch = buffer.Get<uint8_t>();
    ScanLayout layout{lines, scan, inner, stride, axes, {size0, step0, size1, step1,
                  size2, step2, size3, step3}, reinterpret_cast<__gm__ int64_t*>(metadata)};
#define SCAN_CASE(kind, storage, accumulator) \
    case kind: ScanLines<storage, accumulator, kind>(pipe, scratch, src, dst, layout, sourceType); break
    switch (resultType) {
        SCAN_CASE(Byte, uint8_t, uint64_t);
        SCAN_CASE(Char, int8_t, uint64_t);
        SCAN_CASE(Short, int16_t, uint64_t);
        SCAN_CASE(Int, int32_t, uint64_t);
        SCAN_CASE(Long, int64_t, uint64_t);
        SCAN_CASE(UInt16, uint16_t, uint64_t);
        SCAN_CASE(UInt32, uint32_t, uint64_t);
        SCAN_CASE(UInt64, uint64_t, uint64_t);
        SCAN_CASE(Bool, uint8_t, float);
        SCAN_CASE(Half, half, float);
        SCAN_CASE(BFloat, bfloat16_t, float);
        SCAN_CASE(Float, float, float);
        SCAN_CASE(ComplexHalf, half, float);
        SCAN_CASE(ComplexFloat, float, float);
    }
#undef SCAN_CASE
}

namespace {
class StridedScan {
    static constexpr uint32_t lanes = 64;
    static constexpr uint32_t steps = 32;
    static constexpr uint32_t elements = lanes * steps;
    static constexpr uint32_t slabBytes = elements * sizeof(float);
    static_assert(6 * slabBytes + lanes * sizeof(float) <= 157286);
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<QuePosition::VECCALC> prefixBuffer, offsetBuffer, carryBuffer;
    GlobalTensor<float> source, target;
    int64_t indices, scan, stride;

    __aicore__ inline void InitOffsets(TPipe& pipe) {
        auto offsets = offsetBuffer.Get<int32_t>();
        for (uint32_t pos = 0; pos < 64; ++pos) {
            offsets.SetValue(pos, ((pos % steps) * lanes + pos / steps) * sizeof(float));
        }
        Sync<HardEvent::S_V>(pipe);
        for (uint32_t count = 64; count < elements; count *= 2) {
            Adds(offsets[count], offsets, static_cast<int32_t>(count / steps * sizeof(float)), count);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Load(int64_t offset, uint32_t rows, uint32_t width) {
        auto input = inputs.AllocTensor<float>();
        if (stride == lanes && width == lanes) {
            DataCopy(input, source[offset], rows * lanes);
        } else {
            uint32_t pitch = (width + 7) & ~7u;
            int64_t gap = stride - width;
            bool split = gap > 0x7fffffffLL / 4;
            uint32_t batch = split ? 1 : rows;
            DataCopyExtParams params(static_cast<uint16_t>(batch), width * 4,
                                     split ? 0 : static_cast<uint32_t>(gap * 4),
                                     (lanes - pitch) / 8, 0);
            DataCopyPadExtParams<float> pad(true, 0, static_cast<uint8_t>(pitch - width), 0.0f);
            for (uint32_t row = 0; row < rows; row += batch) {
                DataCopyPad(input[row * lanes], source[offset + row * stride], params, pad);
            }
        }
        inputs.EnQue(input);
    }

    __aicore__ inline void Store(LocalTensor<float> output, int64_t offset,
                                uint32_t rows, uint32_t width) {
        int64_t pitch = indices * scan;
        int64_t gap = pitch - rows;
        if (rows == steps && gap % 8 == 0 && gap / 8 <= 65535) {
            DataCopyParams params(static_cast<uint16_t>(width), steps / 8, 0,
                                  static_cast<uint16_t>(gap / 8));
            DataCopy(target[offset], output, params);
        } else {
            bool split = gap > 0x7fffffffLL / 4;
            uint32_t batch = split ? 1 : width;
            DataCopyExtParams params(static_cast<uint16_t>(batch), rows * 4,
                                     (steps - ((rows + 7) & ~7u)) / 8,
                                     split ? 0 : static_cast<uint32_t>(gap * 4), 0);
            for (uint32_t lane = 0; lane < width; lane += batch) {
                DataCopyPad(target[offset + lane * pitch], output[lane * steps], params);
            }
        }
    }

    __aicore__ inline void Stream(int64_t index, int64_t lane, uint32_t width) {
        auto prefix = prefixBuffer.Get<float>();
        auto carry = carryBuffer.Get<float>();
        auto offsets = offsetBuffer.Get<uint32_t>();
        int64_t base = index * scan * stride + lane;
        int64_t destination = (lane * indices + index) * scan;
        uint32_t rows = scan < steps ? static_cast<uint32_t>(scan) : steps;
        Load(base, rows, width);
        for (int64_t start = 0; start < scan;) {
            int64_t next = start + rows;
            uint32_t nextRows = scan - next < steps ? static_cast<uint32_t>(scan - next) : steps;
            if (nextRows) Load(base + next * stride, nextRows, width);
            auto input = inputs.DeQue<float>();
            auto output = outputs.AllocTensor<float>();
            if (rows < steps) {
                Duplicate(prefix[rows * lanes], 0.0f, (steps - rows) * lanes);
            }
            if (start == 0) DataCopy(prefix, input, lanes);
            else Add(prefix, carry, input, width);
            for (uint32_t row = 1; row < rows; ++row) {
                PipeBarrier<PIPE_V>();
                uint32_t pos = row * lanes;
                Add(prefix[pos], prefix[pos - lanes], input[pos], width);
            }
            PipeBarrier<PIPE_V>();
            if (nextRows) DataCopy(carry, prefix[(rows - 1) * lanes], lanes);
            Gather(output, prefix, offsets, 0u, width * steps);
            PipeBarrier<PIPE_V>();
            inputs.FreeTensor(input);
            outputs.EnQue(output);
            auto ready = outputs.DeQue<float>();
            Store(ready, destination + start, rows, width);
            outputs.FreeTensor(ready);
            start = next;
            rows = nextRows;
        }
    }

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR src, GM_ADDR dst, int64_t count,
                               int64_t length, int64_t columns) {
        indices = count;
        scan = length;
        stride = columns;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src));
        target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
        pipe.InitBuffer(inputs, 2, slabBytes);
        pipe.InitBuffer(outputs, 2, slabBytes);
        pipe.InitBuffer(prefixBuffer, slabBytes);
        pipe.InitBuffer(offsetBuffer, slabBytes);
        pipe.InitBuffer(carryBuffer, lanes * sizeof(float));
        InitOffsets(pipe);
        int64_t tiles = (stride - 1) / lanes + 1;
        for (int64_t job = GetBlockIdx(); job < indices * tiles; job += GetBlockNum()) {
            int64_t lane = (job % tiles) * lanes;
            uint32_t width = stride - lane < lanes ? static_cast<uint32_t>(stride - lane) : lanes;
            Stream(job / tiles, lane, width);
        }
    }
};
}

extern "C" __global__ __aicore__ void strided_scan(GM_ADDR src, GM_ADDR dst, int64_t indices, int64_t scan, int64_t stride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    StridedScan kernel;
    kernel.Run(pipe, src, dst, indices, scan, stride);
}

namespace {
class DenseLastScan {
    static constexpr uint32_t side = 64;
    static constexpr uint32_t elements = side * side;
    static constexpr uint32_t tileBytes = elements * sizeof(float);
    static_assert(6 * tileBytes + side * sizeof(float) <= 157286);
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<QuePosition::VECCALC> prefixBuffer, offsetBuffer, carryBuffer;
    GlobalTensor<float> source, target;
    int64_t scan;
    bool aligned;

    __aicore__ inline void InitOffsets(TPipe& pipe) {
        auto offsets = offsetBuffer.Get<int32_t>();
        for (uint32_t lane = 0; lane < side; ++lane) {
            offsets.SetValue(lane, lane * side * sizeof(float));
        }
        Sync<HardEvent::S_V>(pipe);
        for (uint32_t count = side; count < elements; count *= 2) {
            Adds(offsets[count], offsets, static_cast<int32_t>(count / side * sizeof(float)), count);
            PipeBarrier<PIPE_V>();
        }
    }

    template<bool load>
    __aicore__ inline void Transfer(LocalTensor<float> local, int64_t offset,
                                    uint32_t lines, uint32_t width) {
        if (aligned && width == side) {
            if (scan == side) {
                if constexpr (load) DataCopy(local, source[offset], lines * side);
                else DataCopy(target[offset], local, lines * side);
            } else {
                uint16_t gap = (scan - side) / 8;
                DataCopyParams params(static_cast<uint16_t>(lines), side / 8,
                                      load ? gap : 0, load ? 0 : gap);
                if constexpr (load) DataCopy(local, source[offset], params);
                else DataCopy(target[offset], local, params);
            }
            return;
        }
        uint32_t pitch = (width + 7) & ~7u;
        uint32_t localGap = (side - pitch) / 8;
        int64_t gap = scan - width;
        bool split = gap > 0x7fffffffLL / 4;
        uint32_t batch = split ? 1 : lines;
        uint32_t globalGap = split ? 0 : static_cast<uint32_t>(gap * 4);
        DataCopyExtParams params(static_cast<uint16_t>(batch), width * 4,
                                 load ? globalGap : localGap, load ? localGap : globalGap, 0);
        DataCopyPadExtParams<float> pad(true, 0, static_cast<uint8_t>(pitch - width), 0.0f);
        for (uint32_t line = 0; line < lines; line += batch) {
            int64_t pos = offset + line * scan;
            if constexpr (load) DataCopyPad(local[line * side], source[pos], params, pad);
            else DataCopyPad(target[pos], local[line * side], params);
        }
    }

    __aicore__ inline void Load(int64_t offset, uint32_t lines, uint32_t width) {
        auto input = inputs.AllocTensor<float>();
        Transfer<true>(input, offset, lines, width);
        inputs.EnQue(input);
    }

    __aicore__ inline void Stream(int64_t base, uint32_t lines) {
        auto prefix = prefixBuffer.Get<float>();
        auto offsets = offsetBuffer.Get<uint32_t>();
        auto carry = carryBuffer.Get<float>();
        uint32_t width = scan < side ? static_cast<uint32_t>(scan) : side;
        Load(base, lines, width);
        for (int64_t start = 0; start < scan;) {
            int64_t next = start + width;
            uint32_t nextWidth = scan - next < side ? static_cast<uint32_t>(scan - next) : side;
            if (nextWidth) Load(base + next, lines, nextWidth);
            auto input = inputs.DeQue<float>();
            if (lines < side) {
                Duplicate(input[lines * side], 0.0f, (side - lines) * side);
                PipeBarrier<PIPE_V>();
            }
            Gather(prefix, input, offsets, 0u, width * side);
            if (width < side) Duplicate(prefix[width * side], 0.0f, (side - width) * side);
            PipeBarrier<PIPE_V>();
            inputs.FreeTensor(input);
            if (start != 0) {
                Add(prefix, carry, prefix, lines);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t step = 1; step < width; ++step) {
                uint32_t pos = step * side;
                Add(prefix[pos], prefix[pos - side], prefix[pos], lines);
                PipeBarrier<PIPE_V>();
            }
            if (nextWidth) DataCopy(carry, prefix[(width - 1) * side], side);
            auto output = outputs.AllocTensor<float>();
            Gather(output, prefix, offsets, 0u, lines * side);
            PipeBarrier<PIPE_V>();
            outputs.EnQue(output);
            auto ready = outputs.DeQue<float>();
            Transfer<false>(ready, base + start, lines, width);
            outputs.FreeTensor(ready);
            start = next;
            width = nextWidth;
        }
    }

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR src, GM_ADDR dst, int64_t lines, int64_t length) {
        scan = length;
        aligned = (reinterpret_cast<uint64_t>(src) & 31) == 0 &&
                  (reinterpret_cast<uint64_t>(dst) & 31) == 0 &&
                  scan % 8 == 0 && scan - side <= 65535LL * 8;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src));
        target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
        pipe.InitBuffer(inputs, 2, tileBytes);
        pipe.InitBuffer(outputs, 2, tileBytes);
        pipe.InitBuffer(prefixBuffer, tileBytes);
        pipe.InitBuffer(offsetBuffer, tileBytes);
        pipe.InitBuffer(carryBuffer, side * sizeof(float));
        InitOffsets(pipe);
        int64_t batches = (lines - 1) / side + 1;
        for (int64_t batch = GetBlockIdx(); batch < batches; batch += GetBlockNum()) {
            int64_t first = batch * side;
            uint32_t count = lines - first < side ? static_cast<uint32_t>(lines - first) : side;
            Stream(first * scan, count);
        }
    }
};
}

extern "C" __global__ __aicore__ void dense_last_scan(GM_ADDR src, GM_ADDR dst, int64_t lines, int64_t scan) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    DenseLastScan kernel;
    kernel.Run(pipe, src, dst, lines, scan);
}
