#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_broadcast_direct_store.h"
#include "aclrtlaunch_broadcast_full_vector.h"
#include "aclrtlaunch_broadcast_linear.h"
#include "aclrtlaunch_broadcast_rows.h"
#include "aclrtlaunch_permuted_rows.h"
#include "aclrtlaunch_gather_bytes.h"
#include <algorithm>
#include <numeric>

namespace {
using Format = at::MemoryFormat;

template <typename Launch>
void enqueue(const char* name, aclrtStream stream, Launch launch) {
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch();
    });
}

uint32_t cores(int64_t tasks) {
    return static_cast<uint32_t>(std::min<int64_t>(tasks, 56));
}

at::Tensor run(at::Tensor input, Format format) {
    TORCH_CHECK(format != Format::Preserve, "preserve memory format is unsupported by contiguous");
    TORCH_CHECK(format == Format::Contiguous ||
                (format == Format::ChannelsLast && input.dim() == 4) ||
                (format == Format::ChannelsLast3d && input.dim() == 5),
                "invalid memory format for tensor rank");
    if (input.is_contiguous(format)) return input;
    TORCH_CHECK(!input.is_neg() && !input.is_conj(), "expected materialized input");
    c10::DeviceGuard guard(input.device());
    auto output = at::empty(input.sizes(), input.options(), format);
    if (!input.numel()) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (format == Format::Contiguous && input.dim() == 4 &&
        input.scalar_type() == at::kBFloat16 && input.stride(3) == 1 &&
        input.size(3) % 16 == 0 &&
        (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31) == 0 &&
        (reinterpret_cast<uintptr_t>(output.data_ptr()) & 31) == 0) {
        const int64_t batches = input.size(0), outer = input.size(1);
        const int64_t inner = input.size(2), width = input.size(3);
        const int64_t batchStride = input.stride(0), outerStride = input.stride(1);
        if (inner > 1 && input.stride(2) == 0 && width <= 16384 &&
            inner <= 32768 / width && (batches == 1 || batchStride % 16 == 0) &&
            (outer == 1 || outerStride % 16 == 0)) {
            if (batches * outer <= 56 && outerStride == width &&
                (batches == 1 || batchStride == outer * width) &&
                width <= 128 && inner <= 255) {
                if ((width * sizeof(uint16_t)) % 256 == 0) {
                    if (inner * 256 <= 4096) {
                        enqueue("broadcast_direct_store", stream, [=]() {
                            return ACLRT_LAUNCH_KERNEL(broadcast_direct_store)(
                                static_cast<uint32_t>(batches * outer), stream, input.data_ptr(),
                                output.data_ptr(), static_cast<uint32_t>(inner));
                        });
                        return output;
                    }
                    enqueue("broadcast_full_vector", stream, [=]() {
                        return ACLRT_LAUNCH_KERNEL(broadcast_full_vector)(
                            static_cast<uint32_t>(batches * outer), stream, input.data_ptr(),
                            output.data_ptr(), static_cast<uint32_t>(inner));
                    });
                    return output;
                }
                enqueue("broadcast_linear", stream, [=]() {
                    return ACLRT_LAUNCH_KERNEL(broadcast_linear)(
                        static_cast<uint32_t>(batches * outer), stream, input.data_ptr(),
                        output.data_ptr(), static_cast<uint32_t>(width), static_cast<uint32_t>(inner));
                });
                return output;
            }
            enqueue("broadcast_rows", stream, [=]() {
                return ACLRT_LAUNCH_KERNEL(broadcast_rows)(cores(batches * outer), stream,
                    input.data_ptr(), output.data_ptr(), batches, outer,
                    static_cast<uint32_t>(inner), static_cast<uint32_t>(width), batchStride, outerStride);
            });
            return output;
        }
        if (width <= 24576 && outerStride == width && input.stride(2) == outer * width &&
            (batches == 1 || batchStride == outer * inner * width) &&
            inner <= 65535 / (width / 16)) {
            const int64_t capacity = 24576 / width;
            const uint32_t tileHeads = std::min<int64_t>(inner, std::min<int64_t>(8, capacity));
            const uint32_t tileRows = std::min<int64_t>(outer, capacity / tileHeads);
            const int64_t tasks = batches * ((outer - 1) / tileRows + 1) * ((inner - 1) / tileHeads + 1);
            enqueue("permuted_rows", stream, [=]() {
                return ACLRT_LAUNCH_KERNEL(permuted_rows)(cores(tasks), stream, input.data_ptr(),
                    output.data_ptr(), tasks, outer, inner, static_cast<uint32_t>(width), tileRows, tileHeads);
            });
            return output;
        }
    }

    std::vector<int64_t> axes(input.dim());
    std::iota(axes.begin(), axes.end(), 0);
    std::sort(axes.begin(), axes.end(), [&](int64_t left, int64_t right) {
        return output.stride(left) < output.stride(right);
    });
    const int64_t bytes = input.element_size();
    const int64_t total = input.numel() * bytes;
    int64_t runBytes = bytes;
    std::vector<int64_t> meta;
    for (auto axis : axes) {
        const int64_t extent = input.size(axis);
        if (extent == 1) continue;
        const int64_t stride = input.stride(axis) * bytes;
        if (meta.empty() && stride == runBytes) {
            runBytes *= extent;
        } else if (!meta.empty() && stride == meta.back() * meta[meta.size() - 2]) {
            meta[meta.size() - 2] *= extent;
        } else {
            meta.push_back(extent);
            meta.push_back(stride);
        }
    }
    const uint32_t rank = meta.size() / 2;
    at::Tensor metadata;
    if (rank > 4) metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    meta.resize(8, 0);
    const int64_t tileBytes = runBytes >= 32 ? std::min<int64_t>(runBytes, 49152) : 1024;
    const int64_t tasks = runBytes >= 32 ? total / runBytes * ((runBytes - 1) / tileBytes + 1)
                                         : (total - 1) / tileBytes + 1;
    enqueue("gather_bytes", stream, [=]() {
        return ACLRT_LAUNCH_KERNEL(gather_bytes)(cores(tasks), stream, input.data_ptr(), output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, total, runBytes, tasks, rank,
            meta[0], meta[1], meta[2], meta[3], meta[4], meta[5], meta[6], meta[7]);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("memory_format") = Format::Contiguous);
}
