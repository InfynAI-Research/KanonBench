#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <vector>
#include "repeat_tile.h"
#include "aclrtlaunch_repeat_resident.h"
#include "aclrtlaunch_repeat_packed.h"
#include "aclrtlaunch_replicate_transpose.h"
#include "aclrtlaunch_replicate_strided.h"

namespace {
template <typename Launch>
void enqueue(const char* name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [launch, stream]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

uint32_t blocksFor(int64_t work) {
    return static_cast<uint32_t>(std::min<int64_t>(40, work));
}

int64_t tiles(int64_t length, int64_t unit) {
    return (length - 1) / unit + 1;
}

at::Tensor run(const at::Tensor& input, int64_t repeats, std::optional<int64_t> dim,
               std::optional<int64_t> outputSize) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                input.layout() == at::kStrided, "expected a strided NPU tensor");
    c10::DeviceGuard guard(input.device());
    TORCH_CHECK(repeats >= 0, "repeats must be non-negative");
    const int64_t rank = input.dim();
    const int64_t count = input.numel();
    int64_t axis = dim.value_or(0);
    if (dim.has_value()) {
        TORCH_CHECK_INDEX(axis >= -rank && axis < rank, "dimension out of range");
        if (axis < 0) axis += rank;
    }
    auto shape = dim.has_value() ? input.sizes().vec() : std::vector<int64_t>{count};
    const int64_t width = input.element_size();
    TORCH_CHECK(width > 0 && width <= 16, "unsupported element width");
    TORCH_CHECK(!repeats || (shape[axis] <= INT64_MAX / repeats &&
                count <= INT64_MAX / width / repeats), "repeat_interleave output overflow");
    shape[axis] *= repeats;
    TORCH_CHECK(!outputSize || *outputSize == shape[axis], "incorrect output_size");
    auto output = at::empty(shape, input.options(), at::MemoryFormat::Contiguous);
    if (!count || !repeats) return output;

    // Each repetition copies the complete logical suffix after the axis.
    int64_t inner = 1;
    for (int64_t i = axis + 1; i < static_cast<int64_t>(shape.size()); ++i) inner *= shape[i];
    const int64_t rows = count / inner;
    const int64_t rowBytes = inner * width;
    const int64_t total = count * repeats;
    const bool dense = input.is_contiguous();
    const bool plain = !input.is_neg() && !input.is_conj();
    if (dense && plain) {
        const uintptr_t addresses = reinterpret_cast<uintptr_t>(input.data_ptr()) |
                                    reinterpret_cast<uintptr_t>(output.data_ptr());
        // One read of the entire input. A single 8 KiB tile limits the
        // descriptor to 256 rows. Limit one core to 64 KiB of writes.
        if (count * width <= kRepeatBytes && total * width <= 8 * kRepeatBytes &&
            (addresses & 31u) == 0 && rowBytes % 32 == 0) {
            const uint32_t rowCount = rows;
            const uint32_t bytes = rowBytes;
            const uint32_t copies = repeats;
            enqueue("repeat_resident", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(repeat_resident)(1, stream, input.data_ptr(),
                    output.data_ptr(), rowCount, bytes, copies);
            });
            return output;
        }

        // Each row consumes a multiple of one DMA block in local memory.
        // When the output gap does not fit a descriptor, move one row per DMA.
        const int64_t strips = tiles(rowBytes, kRepeatBytes);
        const int64_t group = strips > 1 || (repeats - 1) * rowBytes > UINT32_MAX
            ? 1 : kRepeatBytes / (tiles(rowBytes, 32) * 32);
        const int64_t work = tiles(rows, group) * strips;
        const uint32_t blocks = blocksFor(work);
        enqueue("repeat_packed", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(repeat_packed)(blocks, stream, input.data_ptr(),
                output.data_ptr(), rows, rowBytes, repeats, strips, group, work);
        });
        return output;
    }

    // For an inner matrix stored by columns, read the unit-stride axis
    // in vectors and transpose in UB. All prefix dimensions may be batched.
    if (plain && width == sizeof(uint16_t) && dim && axis > 0 && axis == rank - 2 &&
        inner % 16 == 0 && input.stride(axis - 1) == 1) {
        const int64_t length = input.size(axis - 1);
        const int64_t planes = input.size(axis);
        const int64_t axisStride = input.stride(axis);
        const int64_t suffixStride = input.stride(axis + 1);
        const int64_t pitch = planes * repeats * inner;
        const int64_t batchSize = length * planes * inner;
        const int64_t batches = count / batchSize;
        int64_t expected = batchSize;
        bool contiguousBatches = true;
        for (int64_t i = axis - 2; i >= 0; --i) {
            if (input.size(i) > 1 && input.stride(i) != expected) contiguousBatches = false;
            expected *= input.size(i);
        }
        if (contiguousBatches && suffixStride >= std::min<int64_t>(64, length) &&
            suffixStride <= INT32_MAX && pitch <= INT32_MAX) {
            const uint32_t blocks = blocksFor(batches * planes * tiles(length, 64) * tiles(inner, 64));
            enqueue("replicate_transpose", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(replicate_transpose)(blocks, stream, input.data_ptr(),
                    output.data_ptr(), length, planes, inner, axisStride, suffixStride, repeats, batches);
            });
            return output;
        }
    }

    // Generic scatter-free gather, including expanded and lazy views.
    const uint32_t flags = (input.is_neg() ? 1u : 0u) | (input.is_conj() ? 2u : 0u) |
        (input.is_complex() ? 4u : 0u) |
        (input.is_neg() && c10::isIntegralType(input.scalar_type(), true) ? 8u : 0u);
    std::array<int64_t, 8> small{};
    at::Tensor metadata;
    const int64_t dimensions = dense ? 0 : rank;
    if (dimensions > 4) {
        auto meta = input.sizes().vec();
        meta.insert(meta.end(), input.strides().begin(), input.strides().end());
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    } else {
        for (int64_t i = 0; i < dimensions; ++i) {
            small[i] = input.size(i);
            small[i + 4] = input.stride(i);
        }
    }
    const uint32_t blocks = blocksFor(tiles(total, 256));
    enqueue("replicate_strided", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(replicate_strided)(blocks, stream, input.data_ptr(),
            output.data_ptr(), metadata.defined() ? metadata.data_ptr() : nullptr,
            total, inner, repeats, width, dimensions, small[0], small[1], small[2], small[3],
            small[4], small[5], small[6], small[7], flags);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("run", &run, py::arg("self"), py::arg("repeats"),
               py::arg("dim") = py::none(), py::kw_only(), py::arg("output_size") = py::none());
}
