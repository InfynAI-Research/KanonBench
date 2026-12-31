#include "kernel_operator.h"
using namespace AscendC;
constexpr uint32_t shards = 32, tile = 8192, slot = 16;
constexpr uint32_t wideTile = 16384;
enum class Segment { Whole, First, Middle, Last };
template <uint32_t capacity = tile, Segment segment = Segment::Whole>
__simd_vf__ inline void scanTile(__ubuf__ uint32_t* data, uint32_t valid, uint32_t base, uint32_t offset = 0) {
    constexpr uint32_t lanes = GetVecLen() / sizeof(uint32_t);
    Reg::RegTensor<uint32_t> bits, magnitude, ordered, flip, sign, ones, magMask;
    Reg::RegTensor<uint32_t> best, positions, earliest, maximum, broadcast, minimum;
    Reg::MaskReg negative, nan, improved, matched;
    uint32_t remaining = valid, fullCount = lanes, oneCount = 1;
    auto full = Reg::UpdateMask<uint32_t>(fullCount);
    auto one = Reg::UpdateMask<uint32_t>(oneCount);
    Reg::Duplicate(sign, 0x80000000U); Reg::Duplicate(ones, 0xffffffffU);
    Reg::Duplicate(magMask, 0x7fffffffU);
    if constexpr (segment == Segment::Middle || segment == Segment::Last) {
        Reg::LoadAlign(best, data);
        Reg::LoadAlign(earliest, data + lanes);
    } else {
        Reg::Duplicate(best, 0U);
        Reg::Duplicate(earliest, 0xffffffffU);
    }
    const uint32_t pairs = valid / (2 * lanes);
    Reg::RegTensor<uint32_t> bestLater, earliestLater;
    Reg::RegTensor<uint32_t> bitsLater, magnitudeLater, orderedLater, flipLater, positionsLater;
    Reg::MaskReg negativeLater, nanLater, improvedLater;
    Reg::Duplicate(bestLater, 0U);
    Reg::Duplicate(earliestLater, 0xffffffffU);
    for (uint16_t group = 0; group < pairs; ++group) {
        uint32_t start = group * lanes;
        uint32_t later = start + pairs * lanes;
        Reg::LoadAlign(bits, data + offset + start);
        Reg::LoadAlign(bitsLater, data + offset + later);
        Reg::And(magnitude, bits, magMask, full);
        Reg::And(magnitudeLater, bitsLater, magMask, full);
        Reg::Compares<uint32_t, CMPMODE::GE>(negative, bits, 0x80000000U, full);
        Reg::Compares<uint32_t, CMPMODE::GE>(negativeLater, bitsLater, 0x80000000U, full);
        Reg::Compares<uint32_t, CMPMODE::GT>(nan, magnitude, 0x7f800000U, full);
        Reg::Compares<uint32_t, CMPMODE::GT>(nanLater, magnitudeLater, 0x7f800000U, full);
        Reg::Sub(flip, sign, magnitude, full);
        Reg::Sub(flipLater, sign, magnitudeLater, full);
        Reg::Xor(ordered, bits, sign, full);
        Reg::Xor(orderedLater, bitsLater, sign, full);
        Reg::Select(ordered, flip, ordered, negative);
        Reg::Select(orderedLater, flipLater, orderedLater, negativeLater);
        Reg::Select(ordered, ones, ordered, nan);
        Reg::Select(orderedLater, ones, orderedLater, nanLater);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(positions), static_cast<int32_t>(base + start));
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(positionsLater), static_cast<int32_t>(base + later));
        Reg::Compare<uint32_t, CMPMODE::GT>(improved, ordered, best, full);
        Reg::Compare<uint32_t, CMPMODE::GT>(improvedLater, orderedLater, bestLater, full);
        Reg::Select(earliest, positions, earliest, improved);
        Reg::Select(earliestLater, positionsLater, earliestLater, improvedLater);
        Reg::Select(best, ordered, best, improved);
        Reg::Select(bestLater, orderedLater, bestLater, improvedLater);
    }
    Reg::Compare<uint32_t, CMPMODE::GT>(improved, bestLater, best, full);
    Reg::Select(earliest, earliestLater, earliest, improved);
    Reg::Select(best, bestLater, best, improved);
    remaining = valid - 2 * pairs * lanes;
    for (uint16_t group = 2 * pairs; group < (valid + lanes - 1) / lanes; ++group) {
        uint32_t start = group * lanes;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::LoadAlign(bits, data + offset + start);
        Reg::And(magnitude, bits, magMask, active);
        Reg::Compares<uint32_t, CMPMODE::GE>(negative, bits, 0x80000000U, active);
        Reg::Compares<uint32_t, CMPMODE::GT>(nan, magnitude, 0x7f800000U, active);
        // Encode both signs around the same zero key. Negative numbers use
        // a descending unsigned magnitude, preserving subnormals and -0.
        Reg::Sub(flip, sign, magnitude, active);
        Reg::Xor(ordered, bits, sign, active);
        Reg::Select(ordered, flip, ordered, negative);
        Reg::Select(ordered, ones, ordered, nan);
        Reg::Compare<uint32_t, CMPMODE::GT>(improved, ordered, best, active);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(positions), static_cast<int32_t>(base + start));
        Reg::Select(earliest, positions, earliest, improved);
        Reg::Select(best, ordered, best, improved);
    }
    if constexpr (segment == Segment::First || segment == Segment::Middle) {
        Reg::StoreAlign(data, best, full);
        Reg::StoreAlign(data + lanes, earliest, full);
        return;
    }
    Reg::Reduce<Reg::ReduceType::MAX>(maximum, best, full);
    Reg::Duplicate(broadcast, maximum, full);
    Reg::Compare<uint32_t, CMPMODE::EQ>(matched, best, broadcast, full);
    Reg::Reduce<Reg::ReduceType::MIN>(minimum, earliest, matched);
    if constexpr (capacity == wideTile) {
        uint32_t words = 8;
        auto recordMask = Reg::UpdateMask<uint32_t>(words);
        Reg::Xor(positions, minimum, ones, one);
        Reg::Select(best, positions, broadcast, one);
        Reg::StoreAlign(data + capacity, best, recordMask);
    } else {
        Reg::StoreAlign(data + capacity, maximum, one);
        Reg::StoreAlign(data + capacity + 8, minimum, one);
    }
}
__aicore__ inline void publishWide(GM_ADDR input, GM_ADDR workspace, uint32_t valid, LocalTensor<uint32_t> local) {
    GlobalTensor<uint32_t> row, partials;
    row.SetGlobalBuffer((__gm__ uint32_t*)input);
    partials.SetGlobalBuffer((__gm__ uint32_t*)workspace);
    uint32_t shard = GetBlockIdx(), begin = shard * valid;
    auto data = (__ubuf__ uint32_t*)local.GetPhyAddr();
    if (valid > tile) {
        constexpr uint32_t lanes = GetVecLen() / sizeof(uint32_t);
        uint32_t first = ((valid + 2 * lanes) / (4 * lanes)) * lanes;
        uint32_t second = ((valid + lanes) / (2 * lanes)) * lanes;
        uint32_t third = ((3 * valid + 2 * lanes) / (4 * lanes)) * lanes;
        DataCopy(local, row[begin], first);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(local[first], row[begin + first], second - first);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        DataCopy(local[second], row[begin + second], third - second);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        DataCopy(local[third], row[begin + third], valid - third);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        scanTile<wideTile, Segment::First>(data, first, begin);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        scanTile<wideTile, Segment::Middle>(data, second - first, begin + first, first);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        scanTile<wideTile, Segment::Middle>(data, third - second, begin + second, second);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        scanTile<wideTile, Segment::Last>(data, valid - third, begin + third, third);
    } else {
        DataCopy(local, row[begin], valid);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        scanTile<wideTile>(data, valid, begin);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(partials[shard * slot], local[wideTile], 8);
}
template <uint32_t participants = shards>
__aicore__ inline void publish(GM_ADDR input, GM_ADDR workspace, uint32_t width, LocalTensor<uint32_t> local) {
    GlobalTensor<uint32_t> row, partials;
    row.SetGlobalBuffer((__gm__ uint32_t*)input);
    partials.SetGlobalBuffer((__gm__ uint32_t*)workspace);
    uint32_t shard = GetBlockIdx(), count = width / participants, begin = shard * count;
    uint32_t best = 0, index = begin;
    for (uint32_t offset = 0; offset < count; offset += tile) {
        uint32_t valid = count - offset < tile ? count - offset : tile;
        DataCopy(local, row[begin + offset], valid);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        scanTile((__ubuf__ uint32_t*)local.GetPhyAddr(), valid, 0);
        SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        uint32_t value = local.GetValue(tile);
        if (value > best) { best = value; index = begin + offset + local.GetValue(tile + 8); }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    }
    if constexpr (participants == 16) {
        local.SetValue(0, ~index); local.SetValue(1, best);
    } else {
        local.SetValue(0, best); local.SetValue(1, index);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(partials[shard * slot], local, 8);
}
// Divide arbitrary positive lengths without rounding GM reads past the end.
// An empty shard contributes a sentinel key below the key for negative infinity.
__aicore__ inline void publishRagged(GM_ADDR input, GM_ADDR workspace, uint32_t width,
                                    LocalTensor<uint32_t> local) {
    GlobalTensor<uint32_t> row, partials;
    row.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(input), width);
    partials.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(workspace));
    const uint32_t id = GetBlockIdx(), perCore = width / 16, extra = width % 16;
    const uint32_t begin = id * perCore + (id < extra ? id : extra);
    const uint32_t count = perCore + (id < extra);
    uint32_t best = 0, index = 0;
    for (uint32_t offset = 0; offset < count; offset += tile) {
        const uint32_t valid = count - offset < tile ? count - offset : tile;
        DataCopyExtParams copy{1, valid * 4, 0, 0, 0};
        DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
        DataCopyPad(local, row[begin + offset], copy, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        scanTile(reinterpret_cast<__ubuf__ uint32_t*>(local.GetPhyAddr()), valid, 0);
        SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const uint32_t value = local.GetValue(tile);
        if (value > best) { best = value; index = begin + offset + local.GetValue(tile + 8); }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    }
    local.SetValue(0, ~index); local.SetValue(1, best);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(partials[id * slot], local, 8);
}
__aicore__ inline uint64_t packedMax(uint64_t left, uint64_t right) {
    return left > right ? left : right;
}
__aicore__ inline uint64_t groupWinner(LocalTensor<uint64_t> records, uint32_t first) {
    constexpr uint32_t stride = slot / 2;
    uint64_t left = packedMax(records.GetValue(first * stride), records.GetValue((first + 1) * stride));
    uint64_t right = packedMax(records.GetValue((first + 2) * stride), records.GetValue((first + 3) * stride));
    return packedMax(left, right);
}
template <uint32_t participants = shards>
__aicore__ inline void merge(GM_ADDR workspace, GM_ADDR output, LocalTensor<uint32_t> local) {
    GlobalTensor<uint32_t> partials;
    partials.SetGlobalBuffer((__gm__ uint32_t*)workspace);
    DataCopy(local, partials, participants * slot);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    uint32_t index;
    if constexpr (participants == 16) {
        auto records = local.ReinterpretCast<uint64_t>();
        uint64_t lower = packedMax(groupWinner(records, 0), groupWinner(records, 4));
        uint64_t upper = packedMax(groupWinner(records, 8), groupWinner(records, 12));
        index = ~static_cast<uint32_t>(packedMax(lower, upper));
    } else {
        uint32_t best = local.GetValue(0);
        index = local.GetValue(1);
        for (uint32_t shard = 1; shard < participants; ++shard) {
            uint32_t value = local.GetValue(shard * slot);
            if (value > best) { best = value; index = local.GetValue(shard * slot + 1); }
        }
    }
    auto result = local.ReinterpretCast<int64_t>();
    result.SetValue(0, static_cast<int64_t>(index));
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    GlobalTensor<int64_t> destination;
    destination.SetGlobalBuffer((__gm__ int64_t*)output);
    DataCopyPad(destination, result, DataCopyExtParams{1, 8, 0, 0, 0});
}
extern "C" __global__ __aicore__ void row_fused(GM_ADDR input, GM_ADDR partials, GM_ADDR output, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe; TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, (wideTile + slot) * 4);
    auto local = buf.Get<uint32_t>();
    if (GetBlockNum() == 16) {
        if (width % (16 * 8) || reinterpret_cast<uint64_t>(input) % 32) {
            publishRagged(input, partials, width, local);
        } else if (width / 16 <= wideTile) publishWide(input, partials, width / 16, local);
        else publish<16>(input, partials, width, local);
        SyncAll<true>();
        if (GetBlockIdx() == 0) merge<16>(partials, output, local);
    } else {
        publish(input, partials, width, local);
        SyncAll<true>();
        if (GetBlockIdx() == 0) merge(partials, output, local);
    }
}
