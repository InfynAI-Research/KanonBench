#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_dense_gemv.h"
#include "aclrtlaunch_batch_vector_ring.h"
#include "aclrtlaunch_batch_packet_dma.h"
#include "aclrtlaunch_cube_gemv.h"
#include "aclrtlaunch_batch_slab_gather.h"
#include "aclrtlaunch_long_panel_gemv.h"
#include "aclrtlaunch_batch_strip_gemv.h"
#include "aclrtlaunch_empty_contract.h"
#include "aclrtlaunch_general_bmm.h"
#include <algorithm>
#include <cstdint>

namespace {
int32_t arithmeticType(at::ScalarType type) {
    switch (type) {
        case at::kBFloat16: return 0;
        case at::kHalf: return 1;
        case at::kFloat: return 2;
        case at::kDouble: return 3;
        case at::kComplexFloat: return 4;
        case at::kComplexDouble: return 5;
        case at::kByte: return 6;
        case at::kChar: return 7;
        case at::kShort: return 8;
        case at::kInt: return 9;
        case at::kLong: return 10;
        default: TORCH_CHECK(false, "Unsupported bmm dtype: ", type);
    }
}

at::Tensor run(const at::Tensor& left, const at::Tensor& right) {
    TORCH_CHECK(left.dim() == 3 && right.dim() == 3, "bmm requires two rank-3 tensors");
    TORCH_CHECK(left.device() == right.device() && left.device().type() == c10::DeviceType::PrivateUse1,
                "bmm requires tensors on the same NPU");
    TORCH_CHECK(left.layout() == at::kStrided && right.layout() == at::kStrided, "Expected strided tensors");
    TORCH_CHECK(left.scalar_type() == right.scalar_type(), "bmm input dtypes must match");
    const int32_t type = arithmeticType(left.scalar_type());
    const int64_t batches = left.size(0);
    const int64_t rows = left.size(1);
    const int64_t width = left.size(2);
    const int64_t columns = right.size(2);
    TORCH_CHECK(right.size(0) == batches && right.size(1) == width, "Incompatible bmm dimensions");
    c10::DeviceGuard guard(left.device());
    auto output = at::empty({batches, rows, columns}, left.options());
    if (output.numel() == 0) return output;
    if (!width) {
        const int64_t bytes = output.numel() * output.element_size();
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        if (c10_npu::check_enqueue_need_use(stream))
            TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
        const uint32_t blocks = std::min<int64_t>(56, (bytes - 1) / 16384 + 1);
        at_npu::native::OpCommand::RunOpApiV2("empty_contract", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            return ACLRT_LAUNCH_KERNEL(empty_contract)(blocks, stream, output.data_ptr(), bytes);
        });
        return output;
    }
    const int32_t flags = static_cast<int32_t>(left.is_conj()) | (right.is_conj() << 1) |
                          (left.is_neg() << 2) | (right.is_neg() << 3);
    const bool dense = type == 0 && columns == 1 && width <= 4096 && width % 16 == 0 &&
                       left.is_contiguous() && right.is_contiguous() && flags == 0 &&
                       (reinterpret_cast<uintptr_t>(left.data_ptr()) & 31) == 0 &&
                       (reinterpret_cast<uintptr_t>(right.data_ptr()) & 31) == 0;
    // Complete 8-row groups share one RHS. Each core gathers a contiguous
    // output stripe and keeps all RHS vectors intersecting it resident.
    if (dense && rows % 8 == 0 && width % 64 == 0 && width <= 3072 &&
        output.numel() >= 56 * 8 && output.numel() <= 56 * 1024) {
        const uint32_t groups = output.numel() / 8;
        const uint32_t rowGroups = rows / 8;
        constexpr uint32_t blocks = 56;
        const uint32_t quota = groups / blocks, extra = groups % blocks;
        const uint32_t peak = quota + (extra != 0);
        const uint32_t vectors = 1 + (peak + rowGroups - 2) / rowGroups;
        // For short K, prefer one wave of packed reads across the three
        // stages. A fully aligned Cube tile can stream the matrix more
        // efficiently when the stage bank must be refilled.
        const uint32_t capacity = 3072 / width;
        const bool preferCube = capacity >= 3 && peak > 3 * capacity && rows % 64 == 0;
        // A 128-row full-width slab must fit in one 128 KiB slot. K must
        // also pack into whole 256-element L0A units. With 16 rows per
        // group on 28 cores the existing bounds imply at most 2048 rows
        // per core and at most 33 distinct RHS vectors.
        if (preferCube && width % 256 == 0 && width <= 512) {
            constexpr uint32_t cores = 28;
            const uint32_t tiles = output.numel() / 16;
            auto stream = c10_npu::getCurrentNPUStream().stream(false);
            if (c10_npu::check_enqueue_need_use(stream))
                TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
            at_npu::native::OpCommand::RunOpApiV2("batch_slab_gather", [=]() -> int {
                if (c10_npu::check_dequeue_need_use(stream))
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                return ACLRT_LAUNCH_KERNEL(batch_slab_gather)(cores, stream, left.data_ptr(),
                    right.data_ptr(), output.data_ptr(), uint32_t(rows), uint32_t(width),
                    tiles / cores, tiles % cores);
            });
            return output;
        }
        if (!preferCube && vectors * width <= 8192) {
            auto stream = c10_npu::getCurrentNPUStream().stream(false);
            if (c10_npu::check_enqueue_need_use(stream))
                TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
            // Pack several 8-row groups when at least three fit in a stage.
            // Leave at least a wave of work for the three independent stages.
            const uint32_t packet = capacity >= 3 ? std::min(capacity, (peak + 2) / 3) : 1;
            at_npu::native::OpCommand::RunOpApiV2(packet > 1 ? "batch_packet_dma" : "batch_vector_ring", [=]() -> int {
                if (c10_npu::check_dequeue_need_use(stream))
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                if (packet > 1) {
                    return ACLRT_LAUNCH_KERNEL(batch_packet_dma)(blocks, stream, left.data_ptr(),
                        right.data_ptr(), output.data_ptr(), rowGroups, uint32_t(width), quota, extra, packet);
                }
                return ACLRT_LAUNCH_KERNEL(batch_vector_ring)(blocks, stream, left.data_ptr(),
                    right.data_ptr(), output.data_ptr(), rowGroups, uint32_t(width), quota, extra);
            });
            return output;
        }
    }
    // A complete 64-row tile and 64-element K alignment admit a short last MMAD.
    const bool longPanel = dense && rows % 32 == 0 && width >= 1536 && width % 512 == 0;
    const bool cube = longPanel || (dense && rows % 64 == 0 && width % 64 == 0);
    // Keep the existing Cube path unless a finer partition reduces the
    // busiest core's rows and its compact RHS working set fits in L0A.
    bool strip = false;
    constexpr int64_t stripRows = 16;
    constexpr int64_t fragmentK = 1024;
    constexpr int64_t compactK = 256;
    constexpr int64_t vectorCapacity = 2 * 4096;
    constexpr int64_t cubeCores = 28;
    if (cube && width >= fragmentK) {
        const int64_t originalRows = longPanel ? 32 : 64;
        const int64_t oldTiles = output.numel() / originalRows;
        const int64_t stripTiles = output.numel() / stripRows;
        const int64_t oldPeak = (1 + (oldTiles - 1) / cubeCores) * (originalRows / stripRows);
        const int64_t newPeak = 1 + (stripTiles - 1) / cubeCores;
        const int64_t perBatch = rows / stripRows;
        const int64_t pitch = (width + compactK - 1) / compactK * compactK;
        // Worst case starts at the final tile of a batch.
        const int64_t maxBatches = 1 + (newPeak + perBatch - 2) / perBatch;
        strip = newPeak < oldPeak && maxBatches <= vectorCapacity / pitch;
    }
    const int64_t groups = cube ? output.numel() / (strip ? stripRows : longPanel ? 32 : 64)
                         : dense ? batches * ((rows - 1) / 16 + 1)
                                 : (output.numel() - 1) / 16 + 1;
    const uint32_t cores = static_cast<uint32_t>(std::min<int64_t>(cube ? cubeCores : 56, groups));
    const int64_t leftBatch = left.stride(0), leftRow = left.stride(1), leftInner = left.stride(2);
    const int64_t rightBatch = right.stride(0), rightInner = right.stride(1), rightCol = right.stride(2);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "NPU stream setup failed");
    }
    at_npu::native::OpCommand::RunOpApiV2(strip ? "batch_strip_gemv" : longPanel ? "long_panel_gemv" : cube ? "cube_gemv" : dense ? "dense_gemv" : "general_bmm", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        if (strip) {
            return ACLRT_LAUNCH_KERNEL(batch_strip_gemv)(cores, stream, left.data_ptr(), right.data_ptr(),
                output.data_ptr(), batches, rows, static_cast<int32_t>(width));
        }
        if (longPanel) {
            return ACLRT_LAUNCH_KERNEL(long_panel_gemv)(cores, stream, left.data_ptr(), right.data_ptr(),
                output.data_ptr(), batches, rows, static_cast<int32_t>(width));
        }
        if (cube) {
            return ACLRT_LAUNCH_KERNEL(cube_gemv)(cores, stream, left.data_ptr(), right.data_ptr(),
                output.data_ptr(), batches, rows, static_cast<int32_t>(width));
        }
        if (dense) {
            return ACLRT_LAUNCH_KERNEL(dense_gemv)(cores, stream, left.data_ptr(), right.data_ptr(),
                output.data_ptr(), batches, rows, static_cast<int32_t>(width));
        }
        return ACLRT_LAUNCH_KERNEL(general_bmm)(cores, stream, left.data_ptr(), right.data_ptr(),
            output.data_ptr(), batches, rows, width, columns, leftBatch, leftRow, leftInner,
            rightBatch, rightInner, rightCol, type, flags);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("mat2"));
}
