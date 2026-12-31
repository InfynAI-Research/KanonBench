#include "kernel_operator.h"

using namespace AscendC;
constexpr uint32_t DECODE_TILE = 5376;
constexpr uint32_t PREFILL_TILE = 10752;

extern "C" __global__ __aicore__ void scale_inplace(GM_ADDR data, GM_ADDR other, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    union { uint32_t bits; float value; } factor;
    GlobalTensor<bfloat16_t> values;
    values.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(data), count);
    TPipe pipe;
    if (count <= DECODE_TILE) {
        TBuf<QuePosition::VECCALC> workspace;
        pipe.InitBuffer(workspace, DECODE_TILE * (2 * sizeof(bfloat16_t) + sizeof(float)));
        auto input = workspace.Get<bfloat16_t>();
        auto output = input[DECODE_TILE];
        auto wide = workspace.Get<float>()[DECODE_TILE];
        input.SetSize(DECODE_TILE);
        output.SetSize(DECODE_TILE);
        wide.SetSize(DECODE_TILE);
        const auto inputReady = pipe.FetchEventID(HardEvent::MTE2_V);
        const auto outputReady = pipe.FetchEventID(HardEvent::V_MTE3);
        DataCopy(input, values[0], count);
        SetFlag<HardEvent::MTE2_V>(inputReady);
        factor.bits = static_cast<uint32_t>(*reinterpret_cast<__gm__ uint16_t*>(other)) << 16;
        WaitFlag<HardEvent::MTE2_V>(inputReady);
        Cast(wide, input, RoundMode::CAST_NONE, count);
        Muls(wide, wide, factor.value, count);
        Cast(output, wide, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(outputReady);
        WaitFlag<HardEvent::V_MTE3>(outputReady);
        DataCopy(values[0], output, count);
        return;
    }
    factor.bits = static_cast<uint32_t>(*reinterpret_cast<__gm__ uint16_t*>(other)) << 16;
    const uint32_t groups = count / 16;
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    const uint32_t first = (groups * block / blocks) * 16;
    const uint32_t end = (groups * (block + 1) / blocks) * 16;
    {
        if (first == end) return;
        TQue<QuePosition::VECIN, 2> prefetch;
        TQue<QuePosition::VECOUT, 1> writeback;
        TBuf<QuePosition::VECCALC> workspace;
        pipe.InitBuffer(prefetch, 2, PREFILL_TILE * 2);
        pipe.InitBuffer(writeback, 2, PREFILL_TILE * 2);
        pipe.InitBuffer(workspace, PREFILL_TILE * 4);
        auto wide = workspace.Get<float>();
        auto initial = prefetch.AllocTensor<bfloat16_t>();
        DataCopy(initial, values[first], end - first < PREFILL_TILE ? end - first : PREFILL_TILE);
        prefetch.EnQue(initial);
        for (uint32_t pos = first; pos < end; pos += PREFILL_TILE) {
            const uint32_t size = end - pos < PREFILL_TILE ? end - pos : PREFILL_TILE;
            const uint32_t next = pos + size;
            if (next < end) {
                auto staged = prefetch.AllocTensor<bfloat16_t>();
                DataCopy(staged, values[next], end - next < PREFILL_TILE ? end - next : PREFILL_TILE);
                prefetch.EnQue(staged);
            }
            auto input = prefetch.DeQue<bfloat16_t>();
            Cast(wide, input, RoundMode::CAST_NONE, size);
            prefetch.FreeTensor(input);
            Muls(wide, wide, factor.value, size);
            auto rounded = writeback.AllocTensor<bfloat16_t>();
            Cast(rounded, wide, RoundMode::CAST_RINT, size);
            writeback.EnQue(rounded);
            auto output = writeback.DeQue<bfloat16_t>();
            DataCopy(values[pos], output, size);
            writeback.FreeTensor(output);
        }
        return;
    }
}
