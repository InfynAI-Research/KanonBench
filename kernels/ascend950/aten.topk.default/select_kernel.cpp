#include "kernel_operator.h"

#ifndef KANON_TUNE_SELECT_UNROLL
#define KANON_TUNE_SELECT_UNROLL 1
#endif
static_assert(KANON_TUNE_SELECT_UNROLL == 1 || KANON_TUNE_SELECT_UNROLL == 2 ||
              KANON_TUNE_SELECT_UNROLL == 4, "Unsupported selection unroll factor");

using namespace AscendC;

namespace {
using Vec = Reg::RegTensor<uint32_t>;
using Mask = Reg::MaskReg;

__simd_callee__ inline void MakeKeys(__ubuf__ uint32_t* input, __ubuf__ uint32_t* keys,
                                     uint32_t count, uint16_t chunks)
{
    Vec sign, magnitudeMask, ones, zero, infinity;
    Reg::Duplicate(sign, 0x80000000U);
    Reg::Duplicate(magnitudeMask, 0x7fffffffU);
    Reg::Duplicate(ones, 0xffffffffU);
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(infinity, 0x7f800000U);
    Mask full = Reg::CreateMask<uint32_t>();
    for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
        Mask valid = Reg::UpdateMask<uint32_t>(count);
        Vec raw, magnitude, flip, key;
        Mask negative, isZero, isNan;
        Reg::LoadAlign(raw, input + chunk * 64);
        Reg::And(magnitude, raw, magnitudeMask, full);
        Reg::Compare<uint32_t, CMPMODE::GE>(negative, raw, sign, full);
        Reg::Compare<uint32_t, CMPMODE::EQ>(isZero, magnitude, zero, full);
        Reg::Compare<uint32_t, CMPMODE::GT>(isNan, magnitude, infinity, full);
        Reg::Select(flip, ones, sign, negative);
        Reg::Xor(key, raw, flip, full);
        Reg::Select(key, sign, key, isZero);
        Reg::Select(key, ones, key, isNan);
        Reg::Select(key, key, zero, valid);
        Reg::StoreAlign(keys + chunk * 64, key, full);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_callee__ inline void SelectOne(__ubuf__ uint32_t* keys, uint16_t chunks, uint32_t rank,
                                     Vec& selected, Vec& selectedKeys, Vec& lanes, Vec& zero,
                                     Vec& invalid, Mask& full)
{
    Vec best, bestIndex, current, position, maximum, winner, broadcast;
    Reg::Duplicate(best, 0U);
    Reg::Duplicate(bestIndex, 0xffffffffU);
    for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
        Mask improves;
        Reg::LoadAlign(current, keys + chunk * 64);
        Reg::Adds(position, lanes, static_cast<uint32_t>(chunk) * 64U, full);
        Reg::Compare<uint32_t, CMPMODE::GT>(improves, current, best, full);
        Reg::Select(bestIndex, position, bestIndex, improves);
        Reg::Max(best, best, current, full);
    }
    Reg::Reduce<ReduceType::MAX>(maximum, best, full);
    Reg::Gather(broadcast, maximum, zero);
    Mask matches, slot;
    Reg::Compare<uint32_t, CMPMODE::EQ>(matches, best, broadcast, full);
    Reg::Select(bestIndex, bestIndex, invalid, matches);
    Reg::Reduce<ReduceType::MIN>(winner, bestIndex, full);
    Reg::Compares<uint32_t, CMPMODE::EQ>(slot, lanes, rank, full);
    Reg::Select(selectedKeys, broadcast, selectedKeys, slot);
    Reg::Gather(broadcast, winner, zero);
    Reg::Select(selected, broadcast, selected, slot);
    for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
        Mask remove;
        Reg::Adds(position, lanes, static_cast<uint32_t>(chunk) * 64U, full);
        Reg::Compare<uint32_t, CMPMODE::EQ>(remove, position, broadcast, full);
        Reg::StoreAlign(keys + chunk * 64, zero, remove);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_callee__ inline void OrderCandidates(Vec& selected, Vec& selectedKeys, Vec& lanes,
                                            Vec& zero, Mask& valid, Mask& full, uint32_t take)
{
    Vec cutoffLane, cutoff, priority, shifted, limit;
    Mask boundary;
    Reg::Duplicate(cutoffLane, take - 1U);
    Reg::Gather(cutoff, selectedKeys, cutoffLane);
    Reg::Compare<uint32_t, CMPMODE::EQ>(boundary, selectedKeys, cutoff, full);
    Reg::Adds(shifted, selected, 1024U, full);
    Reg::Select(priority, shifted, selected, boundary);
    Reg::Duplicate(limit, 2048U);
    Reg::Sub(priority, limit, priority, full);
    Reg::Select(priority, priority, zero, valid);
    Reg::Select(selectedKeys, selectedKeys, zero, valid);
    for (uint16_t pass = 0; pass < 2; ++pass) {
        for (uint16_t size = 2; size <= 32; size *= 2) {
            Vec sizeBits, directionBits;
            Mask reverse;
            Reg::Duplicate(sizeBits, static_cast<uint32_t>(size));
            Reg::And(directionBits, lanes, sizeBits, full);
            Reg::Compares<uint32_t, CMPMODE::NE>(reverse, directionBits, 0U, full);
            for (uint16_t stride = size / 2; stride > 0; stride /= 2) {
                Vec step, peerLane, peerIndex, peerKey, peerPriority;
                Vec localOrder, peerOrder, low, high;
                Mask lower, better, exchange;
                Reg::Duplicate(step, static_cast<uint32_t>(stride));
                Reg::Xor(peerLane, lanes, step, full);
                Reg::Gather(peerIndex, selected, peerLane);
                Reg::Gather(peerKey, selectedKeys, peerLane);
                Reg::Gather(peerPriority, priority, peerLane);
                if (pass == 0) {
                    Reg::Or(localOrder, priority, zero, full);
                    Reg::Or(peerOrder, peerPriority, zero, full);
                } else {
                    Reg::Or(localOrder, selectedKeys, zero, full);
                    Reg::Or(peerOrder, peerKey, zero, full);
                }
                Reg::Compare<uint32_t, CMPMODE::LT>(lower, lanes, peerLane, full);
                Reg::Select(low, localOrder, peerOrder, lower);
                Reg::Select(high, peerOrder, localOrder, lower);
                Reg::Compare<uint32_t, CMPMODE::GT>(better, low, high, full);
                Reg::Xor(exchange, better, reverse, full);
                Reg::Not(exchange, exchange, full);
                Reg::Select(selected, peerIndex, selected, exchange);
                Reg::Select(selectedKeys, peerKey, selectedKeys, exchange);
                Reg::Select(priority, peerPriority, priority, exchange);
            }
        }
    }
}

__simd_vf__ inline void SelectRowVF(__ubuf__ uint32_t* input, __ubuf__ uint32_t* keys,
                                    __ubuf__ uint32_t* values, __ubuf__ uint32_t* indices,
                                    uint32_t count, uint32_t take, uint32_t sorted, uint32_t batched)
{
    uint16_t chunks = static_cast<uint16_t>((count + 63U) / 64U);
    MakeKeys(input, keys, count, chunks);
    Vec lanes, zero, invalid, selected, selectedKeys;
    Reg::Arange((Reg::RegTensor<int32_t>&)lanes, 0);
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(invalid, 0xffffffffU);
    Reg::Duplicate(selected, 0U);
    Reg::Duplicate(selectedKeys, 0U);
    Mask full = Reg::CreateMask<uint32_t>();
    for (uint16_t base = 0; base < take; base += KANON_TUNE_SELECT_UNROLL) {
#pragma unroll
        for (uint16_t offset = 0; offset < KANON_TUNE_SELECT_UNROLL; ++offset) {
            uint32_t rank = base + offset;
            if (rank < take) {
                SelectOne(keys, chunks, rank, selected, selectedKeys, lanes, zero, invalid, full);
            }
        }
    }
    uint32_t remaining = take;
    Mask outputMask = Reg::UpdateMask<uint32_t>(remaining);
    if (batched && sorted && take > 1U) {
        OrderCandidates(selected, selectedKeys, lanes, zero, outputMask, full, take);
    }
    Vec bits;
    Reg::Gather(bits, input, selected, outputMask);
    Reg::StoreAlign(values, bits, outputMask);
    Reg::StoreAlign(indices, selected, outputMask);
}

__simd_callee__ inline void LoadRegisterKey(__ubuf__ uint32_t* input, Vec& key, Mask& valid,
                                           Vec& sign, Vec& magnitudeMask, Vec& infinity,
                                           Vec& invalid, Vec& zero, Mask& full)
{
    Vec raw, magnitude, flip;
    Mask negative, isZero, isNan;
    Reg::LoadAlign(raw, input);
    Reg::And(magnitude, raw, magnitudeMask, full);
    Reg::Compare<uint32_t, CMPMODE::GE>(negative, raw, sign, full);
    Reg::Compare<uint32_t, CMPMODE::EQ>(isZero, magnitude, zero, full);
    Reg::Compare<uint32_t, CMPMODE::GT>(isNan, magnitude, infinity, full);
    Reg::Select(flip, invalid, sign, negative);
    Reg::Xor(key, raw, flip, full);
    Reg::Select(key, sign, key, isZero);
    Reg::Select(key, invalid, key, isNan);
    Reg::Select(key, key, zero, valid);
}

__simd_callee__ inline void MergeRegisterKey(Vec& best, Vec& bestIndex, Vec& key,
                                            Vec& position, Mask& full)
{
    Mask improves;
    Reg::Compare<uint32_t, CMPMODE::GT>(improves, key, best, full);
    Reg::Select(bestIndex, position, bestIndex, improves);
    Reg::Max(best, best, key, full);
}

__simd_callee__ inline void ClearRegisterWinner(Vec& key, Vec& position, Vec& winner,
                                               Vec& zero, Mask& full)
{
    Mask remove;
    Reg::Compare<uint32_t, CMPMODE::EQ>(remove, position, winner, full);
    Reg::Select(key, zero, key, remove);
}

template <uint16_t Chunks>
__simd_vf__ inline void SelectRegisterRowVF(__ubuf__ uint32_t* input, __ubuf__ uint32_t* values,
                                           __ubuf__ uint32_t* indices, uint32_t count, uint32_t take)
{
    Vec lanes, zero, invalid, selected, sign, magnitudeMask, infinity;
    Vec key0, key1, key2, key3, position1, position2, position3;
    Reg::Arange((Reg::RegTensor<int32_t>&)lanes, 0);
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(invalid, 0xffffffffU);
    Reg::Duplicate(selected, 0U);
    Reg::Duplicate(sign, 0x80000000U);
    Reg::Duplicate(magnitudeMask, 0x7fffffffU);
    Reg::Duplicate(infinity, 0x7f800000U);
    Mask full = Reg::CreateMask<uint32_t>();
    Mask valid0 = Reg::UpdateMask<uint32_t>(count);
    LoadRegisterKey(input, key0, valid0, sign, magnitudeMask, infinity, invalid, zero, full);
    if constexpr (Chunks >= 2) {
        Mask valid1 = Reg::UpdateMask<uint32_t>(count);
        LoadRegisterKey(input + 64, key1, valid1, sign, magnitudeMask, infinity, invalid, zero, full);
        Reg::Adds(position1, lanes, 64U, full);
    }
    if constexpr (Chunks >= 3) {
        Mask valid2 = Reg::UpdateMask<uint32_t>(count);
        LoadRegisterKey(input + 128, key2, valid2, sign, magnitudeMask, infinity, invalid, zero, full);
        Reg::Adds(position2, lanes, 128U, full);
    }
    if constexpr (Chunks >= 4) {
        Mask valid3 = Reg::UpdateMask<uint32_t>(count);
        LoadRegisterKey(input + 192, key3, valid3, sign, magnitudeMask, infinity, invalid, zero, full);
        Reg::Adds(position3, lanes, 192U, full);
    }
    for (uint16_t rank = 0; rank < take; ++rank) {
        Vec best, bestIndex, maximum, broadcast, winner;
        Reg::Or(best, key0, zero, full);
        Reg::Or(bestIndex, lanes, zero, full);
        if constexpr (Chunks >= 2) {
            MergeRegisterKey(best, bestIndex, key1, position1, full);
        }
        if constexpr (Chunks >= 3) {
            MergeRegisterKey(best, bestIndex, key2, position2, full);
        }
        if constexpr (Chunks >= 4) {
            MergeRegisterKey(best, bestIndex, key3, position3, full);
        }
        Reg::Reduce<ReduceType::MAX>(maximum, best, full);
        Reg::Gather(broadcast, maximum, zero);
        Mask matches, slot;
        Reg::Compare<uint32_t, CMPMODE::EQ>(matches, best, broadcast, full);
        Reg::Select(bestIndex, bestIndex, invalid, matches);
        Reg::Reduce<ReduceType::MIN>(winner, bestIndex, full);
        Reg::Gather(broadcast, winner, zero);
        Reg::Compares<uint32_t, CMPMODE::EQ>(slot, lanes, static_cast<uint32_t>(rank), full);
        Reg::Select(selected, broadcast, selected, slot);
        ClearRegisterWinner(key0, lanes, broadcast, zero, full);
        if constexpr (Chunks >= 2) {
            ClearRegisterWinner(key1, position1, broadcast, zero, full);
        }
        if constexpr (Chunks >= 3) {
            ClearRegisterWinner(key2, position2, broadcast, zero, full);
        }
        if constexpr (Chunks >= 4) {
            ClearRegisterWinner(key3, position3, broadcast, zero, full);
        }
    }
    Mask outputMask = Reg::UpdateMask<uint32_t>(take);
    Vec bits;
    Reg::Gather(bits, input, selected, outputMask);
    Reg::StoreAlign(values, bits, outputMask);
    Reg::StoreAlign(indices, selected, outputMask);
}

template <typename Element>
__aicore__ inline void StoreResult(GlobalTensor<Element>& destination, LocalTensor<Element> source,
                                   uint32_t count, uint64_t address)
{
    uint32_t bytes = count * sizeof(Element);
    if (((address | bytes) & 31U) == 0) {
        DataCopy(destination, source, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(destination, source, params);
    }
}
}

extern "C" __global__ __aicore__ void select_row(GM_ADDR input, GM_ADDR values, GM_ADDR indices,
                                                 uint32_t count, uint32_t take, uint32_t sorted)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t rowIndex = GetBlockIdx();
    input += rowIndex * count * sizeof(uint32_t);
    values += rowIndex * take * sizeof(uint32_t);
    indices += rowIndex * take * sizeof(int64_t);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> valueQueue, indexQueue;
    TBuf<QuePosition::VECCALC> keyBuffer, narrowBuffer;
    const uint32_t chunks = (count + 63U) / 64U;
    const bool registerRow = GetBlockNum() == 1 && chunks >= 1U && chunks <= 4U;
    uint32_t rowBytes = chunks * 256U;
    pipe.InitBuffer(inputQueue, 1, rowBytes);
    pipe.InitBuffer(valueQueue, 1, 256);
    pipe.InitBuffer(indexQueue, 1, 128);
    if (!registerRow) {
        pipe.InitBuffer(keyBuffer, rowBytes);
    }
    pipe.InitBuffer(narrowBuffer, 256);
    GlobalTensor<uint32_t> source, valueOutput;
    GlobalTensor<int64_t> indexOutput;
    source.SetGlobalBuffer((__gm__ uint32_t*)input, count);
    valueOutput.SetGlobalBuffer((__gm__ uint32_t*)values, take);
    indexOutput.SetGlobalBuffer((__gm__ int64_t*)indices, take);
    auto row = inputQueue.AllocTensor<uint32_t>();
    if (((reinterpret_cast<uint64_t>(input) | (count * 4U)) & 31U) == 0) {
        DataCopy(row, source, count);
    } else {
        DataCopyExtParams params{1, count * 4U, 0, 0, 0};
        DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
        DataCopyPad(row, source, params, pad);
    }
    inputQueue.EnQue(row);
    row = inputQueue.DeQue<uint32_t>();
    auto output = valueQueue.AllocTensor<uint32_t>();
    auto wide = indexQueue.AllocTensor<int64_t>();
    auto narrow = narrowBuffer.Get<int32_t>();
    auto rowPtr = (__ubuf__ uint32_t*)row.GetPhyAddr();
    auto valuePtr = (__ubuf__ uint32_t*)output.GetPhyAddr();
    auto indexPtr = (__ubuf__ uint32_t*)narrow.GetPhyAddr();
    if (registerRow) {
        switch (chunks) {
            case 1:
                asc_vf_call<SelectRegisterRowVF<1>>(rowPtr, valuePtr, indexPtr, count, take);
                break;
            case 2:
                asc_vf_call<SelectRegisterRowVF<2>>(rowPtr, valuePtr, indexPtr, count, take);
                break;
            case 3:
                asc_vf_call<SelectRegisterRowVF<3>>(rowPtr, valuePtr, indexPtr, count, take);
                break;
            case 4:
                asc_vf_call<SelectRegisterRowVF<4>>(rowPtr, valuePtr, indexPtr, count, take);
                break;
        }
    } else {
        auto keys = keyBuffer.Get<uint32_t>();
        asc_vf_call<SelectRowVF>(rowPtr, (__ubuf__ uint32_t*)keys.GetPhyAddr(), valuePtr,
                                 indexPtr, count, take, sorted, static_cast<uint32_t>(GetBlockNum() > 1));
    }
    Cast(wide, narrow, RoundMode::CAST_NONE, take);
    inputQueue.FreeTensor(row);
    valueQueue.EnQue(output);
    indexQueue.EnQue(wide);
    output = valueQueue.DeQue<uint32_t>();
    wide = indexQueue.DeQue<int64_t>();
    StoreResult(valueOutput, output, take, reinterpret_cast<uint64_t>(values));
    StoreResult(indexOutput, wide, take, reinterpret_cast<uint64_t>(indices));
    valueQueue.FreeTensor(output);
    indexQueue.FreeTensor(wide);
}

extern "C" __global__ __aicore__ void select_singleton(GM_ADDR input, GM_ADDR values, GM_ADDR indices,
                                                       uint64_t total)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 2048;
    const uint64_t step = static_cast<uint64_t>(GetBlockNum()) * tile;
    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> copyQueue;
    TQue<QuePosition::VECOUT, 1> indexQueue;
    pipe.InitBuffer(copyQueue, 1, tile * sizeof(uint32_t));
    pipe.InitBuffer(indexQueue, 1, tile * sizeof(int64_t));
    for (uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * tile; offset < total; offset += step) {
        const uint32_t count = total - offset < tile ? static_cast<uint32_t>(total - offset) : tile;
        auto sourcePtr = (__gm__ uint32_t*)input + offset;
        auto valuePtr = (__gm__ uint32_t*)values + offset;
        auto indexPtr = (__gm__ int64_t*)indices + offset;
        GlobalTensor<uint32_t> source, valueOutput;
        GlobalTensor<int64_t> indexOutput;
        source.SetGlobalBuffer(sourcePtr, count);
        valueOutput.SetGlobalBuffer(valuePtr, count);
        indexOutput.SetGlobalBuffer(indexPtr, count);
        auto bits = copyQueue.AllocTensor<uint32_t>();
        if (((reinterpret_cast<uint64_t>(sourcePtr) | (count * 4U)) & 31U) == 0) {
            DataCopy(bits, source, count);
        } else {
            DataCopyExtParams params{1, count * 4U, 0, 0, 0};
            DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
            DataCopyPad(bits, source, params, pad);
        }
        copyQueue.EnQue(bits);
        auto zeros = indexQueue.AllocTensor<int64_t>();
        Duplicate(zeros.ReinterpretCast<int32_t>(), static_cast<int32_t>(0), count * 2U);
        indexQueue.EnQue(zeros);
        bits = copyQueue.DeQue<uint32_t>();
        StoreResult(valueOutput, bits, count, reinterpret_cast<uint64_t>(valuePtr));
        copyQueue.FreeTensor(bits);
        zeros = indexQueue.DeQue<int64_t>();
        StoreResult(indexOutput, zeros, count, reinterpret_cast<uint64_t>(indexPtr));
        indexQueue.FreeTensor(zeros);
    }
}
