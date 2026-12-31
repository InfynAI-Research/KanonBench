#include "kernel_operator.h"
#include "neg_vector.h"

using namespace AscendC;
using namespace NegVector;

template <typename Word>
__aicore__ inline void MicroNeg(GM_ADDR source, GM_ADDR destination, uint32_t rows,
                                uint32_t width, uint32_t pitch, bool padded) {
    uint32_t core = GetBlockIdx();
    uint32_t cores = GetBlockNum();
    uint32_t first = rows * core / cores;
    uint32_t assigned = rows * (core + 1) / cores - first;
    uint32_t count = assigned * width;
    GlobalTensor<Word> input;
    GlobalTensor<Word> output;
    input.SetGlobalBuffer((__gm__ Word*)source + first * pitch);
    output.SetGlobalBuffer((__gm__ Word*)destination + first * width);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 2 * tileBytes + 256);
    auto packed = storage.Get<Word>();
    auto result = packed[tileBytes / sizeof(Word)];
    auto signs = packed[2 * tileBytes / sizeof(Word)];
    if (padded) {
        DataCopyExtParams params(1, count * sizeof(Word), 0, 0, 0);
        DataCopyPad(packed, input, params, DataCopyPadExtParams<Word>());
    } else {
        DataCopyParams params(assigned, width * sizeof(Word) / 32,
                              (pitch - width) * sizeof(Word) / 32, 0);
        DataCopy(packed, input, params);
    }
    InitSign(signs);
    Sync<HardEvent::MTE2_V>(pipe);
    ToggleSign(result, packed, signs, count);
    Sync<HardEvent::V_MTE3>(pipe);
    if (padded) {
        DataCopyPad(output, result, DataCopyExtParams(1, count * sizeof(Word), 0, 0, 0));
    } else {
        DataCopy(output, result, count);
    }
}

extern "C" __global__ __aicore__ void neg_rows(GM_ADDR source, GM_ADDR destination,
                                             uint32_t rows, uint32_t width, uint32_t pitch,
                                             uint32_t rowsPerCore) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (rowsPerCore == 0) {
        MicroNeg<uint16_t>(source, destination, rows, width, pitch, false);
        return;
    }
    const uint32_t first = GetBlockIdx() * rowsPerCore;
    const uint32_t count = rowsPerCore * width;
    GlobalTensor<uint16_t> input;
    GlobalTensor<uint16_t> output;
    input.SetGlobalBuffer((__gm__ uint16_t*)source + first * pitch);
    output.SetGlobalBuffer((__gm__ uint16_t*)destination + first * width);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 2 * tileBytes + 256);
    auto packed = storage.Get<uint16_t>();
    auto result = packed[tileBytes / sizeof(uint16_t)];
    auto signs = packed[2 * tileBytes / sizeof(uint16_t)];
    DataCopyParams params(rowsPerCore, width * sizeof(uint16_t) / 32,
                          (pitch - width) * sizeof(uint16_t) / 32, 0);
    DataCopy(packed, input, params);
    InitSign(signs);
    Sync<HardEvent::MTE2_V>(pipe);
    ToggleSign(result, packed, signs, count);
    Sync<HardEvent::V_MTE3>(pipe);
    DataCopy(output, result, count);
}

extern "C" __global__ __aicore__ void neg_dense(GM_ADDR source, GM_ADDR destination,
                                              uint32_t count, uint32_t padded) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t vectorBytes = 256;
    constexpr uint32_t lanes = vectorBytes / sizeof(uint32_t);
    if (!padded && count <= lanes) {
        GlobalTensor<uint32_t> input;
        GlobalTensor<uint32_t> output;
        input.SetGlobalBuffer((__gm__ uint32_t*)source);
        output.SetGlobalBuffer((__gm__ uint32_t*)destination);
        TPipe pipe;
        TBuf<TPosition::VECCALC> storage;
        pipe.InitBuffer(storage, 3 * vectorBytes);
        auto packed = storage.Get<uint32_t>();
        auto result = packed[lanes];
        auto signs = packed[2 * lanes];
        DataCopy(packed, input, count);
        InitSign(signs);
        Sync<HardEvent::MTE2_V>(pipe);
        ToggleSingleSignVF((__ubuf__ uint32_t*)result.GetPhyAddr(),
                           (__ubuf__ uint32_t*)packed.GetPhyAddr(),
                           (__ubuf__ uint32_t*)signs.GetPhyAddr(), count);
        Sync<HardEvent::V_MTE3>(pipe);
        DataCopy(output, result, count);
        return;
    }
    MicroNeg<uint32_t>(source, destination, 1, count, count, padded != 0);
}
