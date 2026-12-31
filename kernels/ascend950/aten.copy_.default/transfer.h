#pragma once

#include <algorithm>
#include <torch/extension.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_pitched_copy.h"

#define KANON_TUNE_TILE_ROWS 256
#define KANON_TUNE_CORE_COUNT 28

static bool tryPitched(const at::Tensor& dst, const at::Tensor& src, aclrtStream stream) {
    if (dst.dim() != 4 || src.dim() != 4 || dst.scalar_type() != at::kBFloat16 ||
        src.scalar_type() != dst.scalar_type() || dst.stride(3) != 1 || src.stride(3) != 1 ||
        dst.size(3) != src.size(3) || dst.size(2) != src.size(2) ||
        dst.size(0) != src.size(0) || dst.size(1) < 2 || dst.size(2) < 2) return false;
    const int64_t batches = dst.size(0);
    const int64_t heads = dst.size(1);
    const int64_t sequences = dst.size(2);
    const int64_t rowBytes = dst.size(3) * 2;
    const bool broadcast = src.size(1) == 1 || src.stride(1) == 0;
    if (src.size(1) != heads && src.size(1) != 1) return false;
    const int64_t srcBatch = batches == 1 ? 0 : src.stride(0) * 2;
    const int64_t dstBatch = batches == 1 ? 0 : dst.stride(0) * 2;
    const int64_t srcHead = broadcast ? 0 : src.stride(1) * 2;
    const int64_t dstHead = dst.stride(1) * 2;
    const int64_t srcSequence = src.stride(2) * 2;
    const int64_t dstSequence = dst.stride(2) * 2;
    if ((reinterpret_cast<uintptr_t>(src.data_ptr()) | reinterpret_cast<uintptr_t>(dst.data_ptr()) |
         rowBytes | srcBatch | dstBatch | srcHead | dstHead | srcSequence | dstSequence) & 31) return false;
    if (dstSequence < rowBytes || dstHead < (sequences - 1) * dstSequence + rowBytes) return false;
    if (broadcast) {
        if (srcSequence != rowBytes) return false;
    } else if (srcHead < rowBytes || srcSequence < (heads - 1) * srcHead + rowBytes) {
        return false;
    }
    if (batches > 1 && (srcBatch < (sequences - 1) * srcSequence + (heads - 1) * srcHead + rowBytes ||
                        dstBatch < (sequences - 1) * dstSequence + (heads - 1) * dstHead + rowBytes)) return false;
    const int64_t rowCap = broadcast ? 128 : KANON_TUNE_TILE_ROWS;
    const int64_t coreCap = broadcast ? 56 : KANON_TUNE_CORE_COUNT;
    int64_t tileRows = std::min<int64_t>({rowCap, 4095, 98304 / rowBytes, sequences});
    if (tileRows < 1 || (srcSequence - rowBytes) / 32 > 65535 ||
        (dstSequence - rowBytes) / 32 > 65535) tileRows = 1;
    const int64_t tiles = batches * ((sequences - 1) / tileRows + 1);
    const int64_t groupCount = broadcast ? std::min(heads, (coreCap - 1) / tiles + 1) : heads;
    const int64_t headGroup = (heads - 1) / groupCount + 1;
    const uint32_t cores = static_cast<uint32_t>(std::min(coreCap, tiles * ((heads - 1) / headGroup + 1)));
    at_npu::native::OpCommand::RunOpApiV2("pitched_copy", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(pitched_copy)(cores, stream, src.data_ptr(), dst.data_ptr(),
            batches, heads, sequences, rowBytes, srcBatch, srcHead, srcSequence,
            dstBatch, dstHead, dstSequence, tileRows, headGroup);
    });
    return true;
}
