#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <limits>
#include <optional>
#include <vector>
#include "aclrtlaunch_repeat_dense.h"
#include "aclrtlaunch_repeat_grouped.h"
#include "aclrtlaunch_repeat_grouped_two.h"
#include "aclrtlaunch_repeat_grouped_three.h"
#include "aclrtlaunch_repeat_stream.h"
#include "aclrtlaunch_repeat_generic.h"

namespace {
int64_t checkedProduct(int64_t left, int64_t right) {
    TORCH_CHECK(!right || left <= std::numeric_limits<int64_t>::max() / right,
                "repeat_interleave size overflow");
    return left * right;
}

uint32_t blocks(int64_t tasks) {
    return static_cast<uint32_t>(std::min<int64_t>(56, tasks));
}

template <typename Launch>
void enqueue(const char* name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

at::Tensor run(at::Tensor self, int64_t repeats, std::optional<int64_t> dim,
               std::optional<int64_t> outputSize) {
    TORCH_CHECK(repeats >= 0, "Repeats must be non-negative");
    c10::DeviceGuard guard(self.device());
    const int64_t rank = self.dim();
    const bool flatten = !dim.has_value() || rank == 0;
    const int64_t dimensions = std::max<int64_t>(1, rank);
    int64_t axis = dim.value_or(0);
    TORCH_CHECK_INDEX(axis >= -dimensions && axis < dimensions, "Dimension out of range");
    if (axis < 0) axis += dimensions;
    const int64_t elements = self.numel();
    auto shape = flatten ? std::vector<int64_t>{elements} : self.sizes().vec();
    shape[axis] = checkedProduct(shape[axis], repeats);
    TORCH_CHECK(!outputSize || *outputSize == shape[axis], "repeat_interleave output_size mismatch");
    const int64_t itemBytes = self.element_size();
    const int64_t outputBytes = checkedProduct(checkedProduct(elements, repeats), itemBytes);
    auto output = at::empty(shape, self.options());
    if (!outputBytes) return output;

    int64_t inner = 1;
    if (!flatten) {
        for (int64_t index = axis + 1; index < rank; ++index) inner *= self.size(index);
    }
    const int64_t slices = elements / inner;
    const int64_t width = inner * itemBytes;
    const bool contiguous = self.is_contiguous();
    const bool bf16 = self.scalar_type() == at::kBFloat16;
    const bool aligned = ((reinterpret_cast<uintptr_t>(self.data_ptr()) |
                           reinterpret_cast<uintptr_t>(output.data_ptr()) | width) & 31) == 0;
    if (contiguous && bf16 && aligned && outputBytes <= 65536) {
        if (width <= 2048 && slices >= 2 && (repeats == 2 || repeats == 3)) {
            const int64_t group = std::min<int64_t>(slices, 2048 / width);
            if (slices % group == 0 && slices / group <= 56) {
                const auto count = static_cast<uint32_t>(slices / group);
                const auto sliceBytes = static_cast<uint32_t>(width);
                const auto groupSize = static_cast<uint32_t>(group);
                if (repeats == 2) {
                    enqueue("repeat_grouped_two", [=](aclrtStream stream) -> int {
                        return ACLRT_LAUNCH_KERNEL(repeat_grouped_two)(count, stream,
                            self.data_ptr(), output.data_ptr(), sliceBytes, groupSize);
                    });
                } else {
                    enqueue("repeat_grouped_three", [=](aclrtStream stream) -> int {
                        return ACLRT_LAUNCH_KERNEL(repeat_grouped_three)(count, stream,
                            self.data_ptr(), output.data_ptr(), sliceBytes, groupSize);
                    });
                }
                return output;
            }
            const auto count = blocks((slices + group - 1) / group);
            enqueue("repeat_grouped", [=](aclrtStream stream) -> int {
                return ACLRT_LAUNCH_KERNEL(repeat_grouped)(count, stream, self.data_ptr(),
                    output.data_ptr(), slices, width, repeats, group);
            });
            return output;
        }
        const auto count = blocks(slices * ((width - 1) / 2048 + 1));
        enqueue("repeat_dense", [=](aclrtStream stream) -> int {
            return ACLRT_LAUNCH_KERNEL(repeat_dense)(count, stream, self.data_ptr(),
                output.data_ptr(), slices, width, repeats);
        });
        return output;
    }

    if (!flatten && bf16 && axis >= 1 && axis == rank - 2) {
        const int64_t sequence = self.size(axis - 1);
        const int64_t heads = self.size(axis);
        const int64_t features = self.size(axis + 1);
        int64_t batchStride = sequence * heads * features;
        const int64_t batches = elements / batchStride;
        bool permuted = self.stride(axis - 1) == 1 && self.stride(axis + 1) == sequence &&
                        self.stride(axis) == sequence * features;
        for (int64_t index = axis - 2; index >= 0 && permuted; --index) {
            permuted = self.size(index) == 1 || self.stride(index) == batchStride;
            batchStride *= self.size(index);
        }
        if (permuted) {
            const auto count = blocks(batches * heads * ((sequence - 1) / 64 + 1) *
                                      ((features - 1) / 128 + 1));
            enqueue("repeat_stream", [=](aclrtStream stream) -> int {
                return ACLRT_LAUNCH_KERNEL(repeat_stream)(count, stream, self.data_ptr(),
                    output.data_ptr(), batches, sequence, heads, features, repeats);
            });
            return output;
        }
    }

    int64_t runLength = inner;
    at::Tensor metadata;
    const int64_t metadataRank = contiguous ? 0 : rank;
    if (!contiguous) {
        runLength = 1;
        for (int64_t index = rank - 1; index > axis && !flatten; --index) {
            if (self.size(index) == 1) continue;
            if (self.stride(index) != runLength) break;
            runLength *= self.size(index);
        }
        auto meta = self.sizes().vec();
        meta.insert(meta.end(), self.strides().begin(), self.strides().end());
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), self.options().dtype(at::kLong));
    }
    const auto count = blocks(elements / runLength * ((runLength * itemBytes - 1) / 8192 + 1));
    enqueue("repeat_generic", [=](aclrtStream stream) -> int {
        return ACLRT_LAUNCH_KERNEL(repeat_generic)(count, stream, self.data_ptr(), output.data_ptr(),
            metadataRank ? metadata.data_ptr() : nullptr, metadataRank, elements, inner, repeats,
            itemBytes, runLength);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("run", &run, py::arg("self"), py::arg("repeats"), py::arg("dim") = py::none(),
               py::kw_only(), py::arg("output_size") = py::none());
}
