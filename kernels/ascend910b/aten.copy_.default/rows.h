#pragma once
#include "aclrtlaunch_copy_rows.h"

#define KANON_TUNE_TILE_BYTES 32768
#define KANON_TUNE_CORES 40

static bool tryRows(const at::Tensor& dst, const at::Tensor& src, aclrtStream stream) {
    if (dst.dim() != 4 || src.dim() > 4 || src.dim() < 2 ||
        dst.scalar_type() != at::kBFloat16 || src.scalar_type() != at::kBFloat16 ||
        dst.is_neg() != src.is_neg() || dst.stride(3) != 1 || src.stride(-1) != 1 ||
        ((reinterpret_cast<uintptr_t>(src.data_ptr()) | reinterpret_cast<uintptr_t>(dst.data_ptr())) & 31))
        return false;
    const int64_t batches = dst.size(0), heads = dst.size(1);
    const int64_t sequence = dst.size(2), width = dst.size(3);
    if (width > 32768 || width % 16 || src.size(-1) != width || src.size(-2) != sequence)
        return false;
    const int64_t srcBatch = src.dim() == 4 && src.size(0) != 1 ? src.stride(0) : 0;
    const int64_t srcHead = src.dim() >= 3 && src.size(-3) != 1 ? src.stride(-3) : 0;
    const int64_t srcSequence = src.stride(-2);
    const int64_t dstBatch = dst.stride(0), dstHead = dst.stride(1), dstSequence = dst.stride(2);
    if ((src.dim() == 4 && src.size(0) != 1 && src.size(0) != batches) ||
        (src.dim() >= 3 && src.size(-3) != 1 && src.size(-3) != heads))
        return false;
    const bool broadcast = srcHead == 0 && heads > 1 && srcSequence == width;
    if (!broadcast && (src.dim() != 4 || !src.sizes().equals(dst.sizes()) ||
        srcHead <= 0 || srcHead >= srcSequence || (batches > 1 && srcBatch <= 0)))
        return false;
    if ((srcHead | srcSequence | dstHead | dstSequence) & 15) return false;
    if (batches > 1 && ((srcBatch | dstBatch) & 15)) return false;
    if (srcSequence < width || dstSequence < width ||
        (srcSequence - width) / 16 > 65535 || (dstSequence - width) / 16 > 65535 ||
        dstHead <= dstSequence || dstHead < (sequence - 1) * dstSequence + width ||
        (batches > 1 && dstBatch < (heads - 1) * dstHead + (sequence - 1) * dstSequence + width))
        return false;
    const uint32_t tileBytes = broadcast ? 32768 : KANON_TUNE_TILE_BYTES;
    if (2 * width > tileBytes) return false;
    const int64_t capacity = std::min<int64_t>(4095, tileBytes / (2 * width));
    const int64_t tiles = 1 + (sequence - 1) / capacity;
    const int64_t rowsPerTile = 1 + (sequence - 1) / tiles;
    const int64_t parallelTiles = batches * tiles;
    const int64_t groups = broadcast ? std::min<int64_t>(heads, 1 + 39 / parallelTiles) : heads;
    const int64_t tasks = parallelTiles * groups;
    const uint32_t cores = std::min<int64_t>(tasks, broadcast ? 40 : KANON_TUNE_CORES);
    at_npu::native::OpCommand::RunOpApiV2("copy_rows", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        return ACLRT_LAUNCH_KERNEL(copy_rows)(cores, stream, src.data_ptr(), dst.data_ptr(),
            tasks, heads, sequence, width, rowsPerTile, tiles, srcBatch, srcHead, srcSequence,
            dstBatch, dstHead, dstSequence, groups, tileBytes);
    });
    return true;
}
