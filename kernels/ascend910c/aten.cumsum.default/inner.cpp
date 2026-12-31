#include "kernel_operator.h"
#include "tiles.h"

using namespace AscendC;

class InnerScan {
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TQue<QuePosition::VECIN, 1> stageInputs[2];
    TQue<QuePosition::VECOUT, 1> stageOutputs[2];
    TBuf<QuePosition::VECCALC> carryBuffer;
    GlobalTensor<float> source, target;
    int64_t inner, scan;

    template<bool aligned, bool load>
    __aicore__ inline void Transfer(LocalTensor<float> local, int64_t offset,
                                    uint32_t rows, uint32_t width) {
        if constexpr (aligned) {
            if (inner == tileCols) {
                if constexpr (load) DataCopy(local, source[offset], rows * tileCols);
                else DataCopy(target[offset], local, rows * tileCols);
                return;
            }
            uint16_t gap = (inner - tileCols) / 8;
            DataCopyParams params(static_cast<uint16_t>(rows), tileCols / 8,
                                  load ? gap : 0, load ? 0 : gap);
            if constexpr (load) DataCopy(local, source[offset], params);
            else DataCopy(target[offset], local, params);
        } else {
            uint32_t pitch = (width + 7) & ~7u;
            int64_t gap = (inner - width) * 4;
            bool split = gap > 0x7fffffffLL;
            uint32_t step = split ? 1 : rows;
            uint32_t bytes = split ? 0 : static_cast<uint32_t>(gap);
            DataCopyExtParams params(static_cast<uint16_t>(step), width * 4,
                                     load ? bytes : 0, load ? 0 : bytes, 0);
            DataCopyPadExtParams<float> pad(true, 0, static_cast<uint8_t>(pitch - width), 0.0f);
            for (uint32_t row = 0; row < rows; row += step) {
                int64_t pos = offset + row * inner;
                if constexpr (load) DataCopyPad(local[row * pitch], source[pos], params, pad);
                else DataCopyPad(target[pos], local[row * pitch], params);
            }
        }
    }

    template<bool alternating>
    __aicore__ inline auto& InputQueue(uint32_t slot) {
        if constexpr (alternating) return stageInputs[slot];
        else return inputs;
    }

    template<bool alternating>
    __aicore__ inline auto& OutputQueue(uint32_t slot) {
        if constexpr (alternating) return stageOutputs[slot];
        else return outputs;
    }

    template<bool aligned, bool alternating = false>
    __aicore__ inline void Load(int64_t offset, uint32_t rows, uint32_t width, uint32_t slot = 0) {
        auto& queue = InputQueue<alternating>(slot);
        auto input = queue.template AllocTensor<float>();
        Transfer<aligned, true>(input, offset, rows, width);
        queue.EnQue(input);
    }

    template<bool aligned, bool pipelined = false, bool alternating = false>
    __aicore__ inline uint32_t Stream(int64_t base, uint32_t width, int64_t nextBase = -1,
                                      uint32_t slot = 0) {
        uint32_t pitch = aligned ? tileCols : ((width + 7) & ~7u);
        uint32_t count = aligned ? tileCols : width;
        auto carry = carryBuffer.Get<float>();
        uint32_t rows = scan < tileRows ? static_cast<uint32_t>(scan) : tileRows;
        if constexpr (!pipelined) Load<aligned>(base, rows, width);
        for (int64_t first = 0; first < scan;) {
            int64_t next = first + rows;
            uint32_t nextRows = scan - next < tileRows ? static_cast<uint32_t>(scan - next) : tileRows;
            uint32_t alternate = alternating ? (slot ^ 1u) : 0;
            if (nextRows) Load<aligned, alternating>(base + next * inner, nextRows, width, alternate);
            else if constexpr (pipelined) {
                if (nextBase >= 0) {
                    uint32_t firstRows = scan < tileRows ? static_cast<uint32_t>(scan) : tileRows;
                    Load<true, alternating>(nextBase, firstRows, tileCols, alternate);
                }
            }
            auto& inputQueue = InputQueue<alternating>(slot);
            auto& outputQueue = OutputQueue<alternating>(slot);
            auto input = inputQueue.template DeQue<float>();
            auto output = outputQueue.template AllocTensor<float>();
            if (first == 0) DataCopy(output, input, pitch);
            else Add(output, carry, input, count);
            for (uint32_t row = 1; row < rows; ++row) {
                PipeBarrier<PIPE_V>();
                uint32_t pos = row * pitch;
                Add(output[pos], output[pos - pitch], input[pos], count);
            }
            if (nextRows) {
                PipeBarrier<PIPE_V>();
                DataCopy(carry, output[(rows - 1) * pitch], pitch);
                PipeBarrier<PIPE_V>();
            }
            outputQueue.EnQue(output);
            inputQueue.FreeTensor(input);
            auto ready = outputQueue.template DeQue<float>();
            Transfer<aligned, false>(ready, base + first * inner, rows, width);
            outputQueue.FreeTensor(ready);
            slot = alternate;
            first = next;
            rows = nextRows;
        }
        return slot;
    }

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR src, GM_ADDR dst, int64_t outer,
                               int64_t length, int64_t columns) {
        inner = columns;
        scan = length;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src));
        target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
        int64_t tiles = (inner - 1) / tileCols + 1;
        int64_t jobs = outer * tiles;
        int64_t cores = GetBlockNum();
        int64_t core = GetBlockIdx();
        bool aligned = (reinterpret_cast<uint64_t>(src) & 31) == 0 &&
                       inner % 8 == 0 && inner - tileCols <= 65535LL * 8;
        if (aligned && inner == tileCols && scan >= 2 * tileRows && jobs >= 2 * cores) {
            constexpr uint32_t slabBytes = tileRows * tileCols * sizeof(float);
            static_assert(4 * slabBytes + tileCols * sizeof(float) <= 157286);
            pipe.InitBuffer(stageInputs[0], 1, slabBytes);
            pipe.InitBuffer(stageInputs[1], 1, slabBytes);
            pipe.InitBuffer(stageOutputs[0], 1, slabBytes);
            pipe.InitBuffer(stageOutputs[1], 1, slabBytes);
            pipe.InitBuffer(carryBuffer, tileCols * sizeof(float));
            int64_t jobSize = scan * tileCols;
            uint32_t slot = 0;
            Load<true, true>(core * jobSize, tileRows, tileCols, slot);
            for (int64_t job = core; job < jobs; job += cores) {
                int64_t nextJob = job + cores;
                int64_t nextBase = nextJob < jobs ? nextJob * jobSize : -1;
                slot = Stream<true, true, true>(job * jobSize, tileCols, nextBase, slot);
            }
            return;
        }
        pipe.InitBuffer(inputs, 2, 64 * 128 * sizeof(float));
        pipe.InitBuffer(outputs, 2, 64 * 128 * sizeof(float));
        pipe.InitBuffer(carryBuffer, 128 * sizeof(float));
        if (aligned && inner == tileCols) {
            if (core >= jobs || scan == 0) return;
            uint32_t firstRows = scan < tileRows ? static_cast<uint32_t>(scan) : tileRows;
            int64_t jobSize = scan * tileCols;
            Load<true>(core * jobSize, firstRows, tileCols);
            for (int64_t job = core; job < jobs; job += cores) {
                int64_t nextJob = job + cores;
                int64_t nextBase = nextJob < jobs ? nextJob * jobSize : -1;
                Stream<true, true>(job * jobSize, tileCols, nextBase);
            }
            return;
        }
        int64_t extra = jobs % cores;
        int64_t begin = core * (jobs / cores) + (core < extra ? core : extra);
        int64_t end = begin + jobs / cores + (core < extra);
        for (int64_t job = begin; job < end; ++job) {
            int64_t column = (job % tiles) * tileCols;
            int64_t base = (job / tiles) * scan * inner + column;
            uint32_t width = inner - column < tileCols ? static_cast<uint32_t>(inner - column) : tileCols;
            if (aligned && width == tileCols) Stream<true>(base, width);
            else Stream<false>(base, width);
        }
    }
};

extern "C" __global__ __aicore__ void inner_scan(GM_ADDR src, GM_ADDR dst, int64_t outer, int64_t scan, int64_t inner) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    InnerScan kernel;
    kernel.Run(pipe, src, dst, outer, scan, inner);
}
