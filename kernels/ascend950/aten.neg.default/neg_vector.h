#pragma once
#include "kernel_operator.h"

namespace NegVector {
using namespace AscendC;
constexpr uint32_t tileBytes = 16384;

__simd_vf__ inline void ToggleSingleSignVF(__ubuf__ uint32_t* output, __ubuf__ uint32_t* input,
                                          __ubuf__ uint32_t* signs, uint32_t count) {
    Reg::RegTensor<uint32_t> values;
    Reg::RegTensor<uint32_t> signBits;
    Reg::RegTensor<uint32_t> result;
    Reg::MaskReg valid = Reg::UpdateMask<uint32_t>(count);
    Reg::LoadAlign(signBits, signs);
    Reg::LoadAlign(values, input);
    Reg::Xor<uint32_t>(result, values, signBits, valid);
    Reg::StoreAlign(output, result, valid);
}

template <typename Word>
__simd_vf__ inline void ToggleSignVF(__ubuf__ Word* output, __ubuf__ Word* input,
                                     __ubuf__ Word* signs, uint32_t count) {
    constexpr uint32_t lanes = 256 / sizeof(Word);
    uint16_t repeats = (count + lanes - 1) / lanes;
    Reg::RegTensor<Word> values;
    Reg::RegTensor<Word> signBits;
    Reg::RegTensor<Word> result;
    Reg::LoadAlign(signBits, signs);
    for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
        Reg::MaskReg valid = Reg::UpdateMask<Word>(count);
        Reg::LoadAlign(values, input + repeat * lanes);
        Reg::Xor<Word>(result, values, signBits, valid);
        Reg::StoreAlign(output + repeat * lanes, result, valid);
    }
}

template <typename Word>
__aicore__ inline void InitSign(LocalTensor<Word> signs) {
    constexpr Word sign = static_cast<Word>(1u << (sizeof(Word) * 8 - 1));
    Duplicate(signs, sign, static_cast<int32_t>(256 / sizeof(Word)));
    PipeBarrier<PIPE_V>();
}

template <typename Word>
__aicore__ inline void ToggleSign(LocalTensor<Word> output, LocalTensor<Word> input,
                                  LocalTensor<Word> signs, uint32_t count) {
    ToggleSignVF<Word>((__ubuf__ Word*)output.GetPhyAddr(), (__ubuf__ Word*)input.GetPhyAddr(),
                       (__ubuf__ Word*)signs.GetPhyAddr(), count);
}

template <HardEvent event>
__aicore__ inline void Sync(TPipe& pipe) {
    auto id = pipe.FetchEventID<event>();
    SetFlag<event>(id);
    WaitFlag<event>(id);
}
}
