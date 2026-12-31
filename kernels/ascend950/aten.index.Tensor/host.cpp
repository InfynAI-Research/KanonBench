#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <optional>
#include <vector>
#include "aclrtlaunch_wide_gather.h"
#include "aclrtlaunch_row_gather.h"
#include "aclrtlaunch_mask_count.h"
#include "aclrtlaunch_mask_scatter.h"
#include "aclrtlaunch_mask_offsets.h"
#include "aclrtlaunch_generic_index.h"
#include "tuning.h"

namespace {
using Tensor = at::Tensor;
using Shape = std::vector<int64_t>;
using Indices = std::vector<std::optional<Tensor>>;

template <typename Launch>
void submit(const char* name, aclrtStream stream, Launch launch, bool sync = false) {
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "NPU stream setup failed");
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch();
    }, sync);
}

bool integerIndex(const Tensor& index) {
    return index.scalar_type() == at::kLong || index.scalar_type() == at::kInt;
}

bool aligned(const Tensor& tensor) {
    return (reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 31) == 0;
}

Tensor leading(const Tensor& input, const Tensor& index, aclrtStream stream) {
    const int64_t extent = input.size(0);
    const int64_t rows = index.numel();
    if (!rows || !input.numel()) {
        auto shape = input.sizes().vec();
        shape[0] = rows;
        TORCH_CHECK(extent || !rows, "index into empty dimension");
        return at::empty(shape, input.options());
    }
    const int64_t rowBytes = (input.numel() / extent) * input.element_size();
    if ((rowBytes & 31) || !aligned(input)) return {};
    auto shape = input.sizes().vec();
    shape[0] = rows;
    auto output = at::empty(shape, input.options());
    if (!aligned(output)) return {};
    if (input.scalar_type() == at::kBFloat16 && index.scalar_type() == at::kLong && rowBytes >= 65536) {
        const int64_t tiles = rows * (1 + (rowBytes - 1) / KANON_TUNE_TILE_BYTES);
        const uint32_t cores = std::min<int64_t>(tiles, KANON_TUNE_CORES);
        submit("wide_gather", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(wide_gather)(cores, stream, input.data_ptr(), index.data_ptr(),
                output.data_ptr(), extent, rows, rowBytes);
        });
    } else {
        const uint32_t cores = std::min<int64_t>(rows, 56);
        const int32_t indexBytes = index.element_size();
        submit("row_gather", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(row_gather)(cores, stream, input.data_ptr(), index.data_ptr(),
                output.data_ptr(), extent, rows, rowBytes, indexBytes);
        });
    }
    return output;
}

struct MappedCounts {
    void* host = nullptr;
    void* device = nullptr;

    MappedCounts() {
        constexpr size_t bytes = 65536;
        TORCH_CHECK(posix_memalign(&host, bytes, bytes) == 0, "mask count allocation failed");
        auto error = aclrtHostRegister(host, bytes, ACL_HOST_REGISTER_MAPPED, &device);
        if (error != ACL_SUCCESS) {
            std::free(host);
            TORCH_CHECK(false, "mask count mapping failed: ", error);
        }
    }

    ~MappedCounts() {
        aclrtHostUnregister(host);
        std::free(host);
    }

    MappedCounts(const MappedCounts&) = delete;
    MappedCounts& operator=(const MappedCounts&) = delete;
};

struct Operand {
    Tensor values;
    int64_t axis;
    bool offsets;
};

Tensor processMask(const Tensor& input, const Tensor& mask, int64_t axis,
                   bool direct, aclrtStream stream) {
    int64_t rank = mask.dim();
    TORCH_CHECK(axis + rank <= input.dim(), "too many mask dimensions");
    for (int64_t dim = 0; dim < rank; ++dim) {
        TORCH_CHECK(mask.size(dim) == input.size(axis + dim), "mask shape mismatch");
    }
    int64_t repeat = 1;
    if (direct) {
        while (rank > 0 && mask.stride(rank - 1) == 0) {
            repeat *= mask.size(--rank);
        }
    }
    const int64_t groups = repeat ? mask.numel() / repeat : 0;
    Shape shape{0};
    if (direct) {
        for (int64_t dim = mask.dim(); dim < input.dim(); ++dim) shape.push_back(input.size(dim));
    }
    auto options = direct ? input.options() : input.options().dtype(at::kLong);
    if (!groups) return at::empty(shape, options);
    MappedCounts counts;
    constexpr int64_t start = 256;
    TORCH_CHECK(start + 3 * rank <= 8192, "mask rank exceeds mapped metadata capacity");
    auto host = static_cast<int64_t*>(counts.host);
    for (int64_t dim = 0; dim < rank; ++dim) {
        host[start + 3 * dim] = mask.size(dim);
        host[start + 3 * dim + 1] = mask.stride(dim);
        host[start + 3 * dim + 2] = input.stride(axis + dim);
    }
    void* mapped = counts.device;
    const uint32_t cores = std::min<int64_t>(56, 1 + (groups - 1) / 4096);
    submit("mask_count", stream, [=]() {
        return ACLRT_LAUNCH_KERNEL(mask_count)(cores, stream, mask.data_ptr(), mapped, mapped,
            start, rank, groups);
    }, true);
    TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "mask count synchronization failed");
    int64_t selected = 0;
    for (uint32_t core = 0; core < cores; ++core) selected += host[4 * core];
    shape[0] = selected * repeat;
    auto output = at::empty(shape, options);
    if (!output.numel()) return output;
    if (direct) {
        const int64_t spanBytes = (input.numel() / groups) * input.element_size();
        submit("mask_scatter", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(mask_scatter)(cores, stream, input.data_ptr(), mask.data_ptr(),
                mapped, mapped, output.data_ptr(), start, rank, groups, spanBytes);
        }, true);
    } else {
        submit("mask_offsets", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(mask_offsets)(cores, stream, mask.data_ptr(), mapped, mapped,
                output.data_ptr(), start, rank, groups);
        }, true);
    }
    TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "mask scatter synchronization failed");
    return output;
}

void broadcast(Shape& shape, const Tensor& index) {
    const int64_t rank = index.dim();
    if (rank > static_cast<int64_t>(shape.size())) shape.insert(shape.begin(), rank - shape.size(), 1);
    for (int64_t dim = 0; dim < rank; ++dim) {
        auto& size = shape[shape.size() - rank + dim];
        const int64_t incoming = index.size(dim);
        TORCH_CHECK(size == incoming || size == 1 || incoming == 1, "indices cannot broadcast");
        if (size == 1) size = incoming;
    }
}

Tensor run(Tensor input, Indices indices) {
    c10::DeviceGuard guard(input.device());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (indices.size() == 1 && indices[0].has_value() && input.dim() > 0) {
        const auto& index = *indices[0];
        TORCH_CHECK(index.device() == input.device(), "index device mismatch");
        if (integerIndex(index) && index.dim() == 1 && index.is_contiguous() && input.is_contiguous()) {
            auto output = leading(input, index, stream);
            if (output.defined()) return output;
        }
        if ((index.scalar_type() == at::kBool || index.scalar_type() == at::kByte) && input.is_contiguous()) {
            return processMask(input, index, 0, true, stream);
        }
    }

    Shape retained;
    Shape advanced;
    std::vector<Operand> operands;
    int64_t axis = 0;
    int64_t insertion = -1;
    bool separated = false;
    for (const auto& optional : indices) {
        if (!optional.has_value()) {
            TORCH_CHECK(axis < input.dim(), "too many indices");
            retained.push_back(axis++);
            continue;
        }
        auto index = *optional;
        TORCH_CHECK(index.device() == input.device(), "index device mismatch");
        if (insertion < 0) insertion = retained.size();
        else if (insertion != static_cast<int64_t>(retained.size())) separated = true;
        if (integerIndex(index)) {
            TORCH_CHECK(axis < input.dim(), "too many indices");
            operands.push_back({index, axis++, false});
        } else {
            TORCH_CHECK(index.scalar_type() == at::kBool || index.scalar_type() == at::kByte,
                        "indices must be integer or boolean tensors");
            auto offsets = processMask(input, index, axis, false, stream);
            operands.push_back({offsets, axis, true});
            axis += index.dim();
        }
        broadcast(advanced, operands.back().values);
    }
    while (axis < input.dim()) retained.push_back(axis++);
    if (separated || insertion < 0) insertion = 0;
    Shape shape;
    Shape strides;
    for (int64_t dim : retained) {
        shape.push_back(input.size(dim));
        strides.push_back(input.stride(dim));
    }
    shape.insert(shape.begin() + insertion, advanced.begin(), advanced.end());
    strides.insert(strides.begin() + insertion, advanced.size(), 0);
    auto output = at::empty(shape, input.options());
    const int64_t elements = output.numel();
    if (!elements) return output;
    const int64_t rank = shape.size();
    Shape meta;
    for (int64_t dim = 0; dim < rank; ++dim) {
        meta.push_back(shape[dim]);
        meta.push_back(strides[dim]);
    }
    for (const auto& operand : operands) {
        const auto& index = operand.values;
        meta.push_back(reinterpret_cast<int64_t>(index.data_ptr()));
        meta.push_back(operand.offsets ? 0 : index.element_size());
        meta.push_back(operand.offsets ? 0 : input.size(operand.axis));
        meta.push_back(operand.offsets ? 0 : input.stride(operand.axis));
        const int64_t first = insertion + static_cast<int64_t>(advanced.size()) - index.dim();
        for (int64_t dim = 0; dim < rank; ++dim) {
            const int64_t local = dim - first;
            meta.push_back(local >= 0 && local < index.dim() && index.size(local) != 1
                           ? index.stride(local) : 0);
        }
    }
    if (meta.empty()) meta.push_back(0);
    auto metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    const int64_t width = input.element_size();
    const uint32_t cores = std::min<int64_t>(56, 1 + (elements - 1) / 256);
    submit("generic_index", stream, [=]() {
        return ACLRT_LAUNCH_KERNEL(generic_index)(cores, stream, input.data_ptr(), metadata.data_ptr(),
            output.data_ptr(), int64_t{0}, rank, static_cast<int64_t>(operands.size()), elements, width);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("indices"));
}
