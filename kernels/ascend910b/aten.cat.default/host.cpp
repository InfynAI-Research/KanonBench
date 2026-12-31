#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <limits>
#include "aclrtlaunch_cat_append.h"
#include "aclrtlaunch_cat_rows.h"
#include "aclrtlaunch_cat_generic.h"
#include "tuning.h"

namespace {
using Tensor = at::Tensor;
using Tensors = std::vector<Tensor>;

template <class Launch>
void submit(const char *name, Launch launch) {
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

bool aligned(const Tensor &tensor) {
    return (reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 31) == 0;
}

bool affinePitch(const Tensor &tensor, int64_t end, uint64_t &pitch) {
    uint64_t count = 1;
    pitch = 0;
    for (int64_t axis = end - 1; axis >= 0; --axis) {
        if (tensor.size(axis) <= 1) continue;
        uint64_t stride = tensor.stride(axis) * tensor.element_size();
        if (count == 1) pitch = stride;
        else if (stride != count * pitch) return false;
        count *= tensor.size(axis);
    }
    return true;
}

bool append(const Tensor &first, const Tensor &second, const Tensor &output, int64_t dim) {
    if (dim != first.dim() - 2 || first.scalar_type() != at::kBFloat16 ||
        second.size(dim) != 1 || first.stride(-1) != 1 || second.stride(-1) != 1 ||
        (first.size(dim) > 1 && first.stride(dim) != first.size(-1)) ||
        !aligned(first) || !aligned(second) || !aligned(output)) return false;
    const uint64_t appendBytes = first.size(-1) * 2;
    const uint64_t prefixBytes = first.size(dim) * appendBytes;
    uint64_t prefixPitch = 0, appendPitch = 0;
    if ((appendBytes & 31) || !affinePitch(second, dim, appendPitch) ||
        (prefixBytes && !affinePitch(first, dim, prefixPitch)) ||
        ((prefixPitch | appendPitch) & 31)) return false;
    const uint64_t groups = second.numel() / second.size(-1);
    const uint64_t tiles = prefixBytes ? (prefixBytes - 1) / KANON_TUNE_TILE_BYTES + 1 : 1;
    const uint32_t blocks = std::min<uint64_t>(groups * tiles, KANON_TUNE_MAX_CORES);
    submit("cat_append", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(cat_append)(blocks, stream, first.data_ptr(), second.data_ptr(),
            output.data_ptr(), groups, prefixBytes, appendBytes, prefixPitch, appendPitch);
    });
    return true;
}

bool joinRows(const Tensor &first, const Tensor &second, const Tensor &output, int64_t dim) {
    if (dim != first.dim() - 1 || first.stride(dim) != 1 || second.stride(dim) != 1 ||
        !first.numel() || !second.numel()) return false;
    const uint64_t unit = first.element_size();
    const uint64_t width = output.size(dim) * unit;
    const bool small = output.nbytes() <= 65536;
    if (width > 65536 || (!small && first.scalar_type() != at::kBFloat16)) return false;
    const uint32_t leftBytes = first.size(dim) * unit;
    const uint32_t rightBytes = second.size(dim) * unit;
    int64_t rowAxis = dim - 1;
    while (rowAxis >= 0 && first.size(rowAxis) == 1) --rowAxis;
    const uint64_t rows = rowAxis < 0 ? 1 : first.size(rowAxis);
    const uint64_t groups = (output.numel() / output.size(dim)) / rows;
    const uint64_t leftPitch = rowAxis < 0 ? leftBytes : first.stride(rowAxis) * unit;
    const uint64_t rightPitch = rowAxis < 0 ? rightBytes : second.stride(rowAxis) * unit;
    uint64_t leftGroup = 0, rightGroup = 0;
    if (!affinePitch(first, rowAxis, leftGroup) || !affinePitch(second, rowAxis, rightGroup)) return false;
    const bool packed = aligned(first) && aligned(second) && aligned(output) &&
        !((leftBytes | rightBytes | leftPitch | rightPitch | leftGroup | rightGroup) & 31) &&
        leftPitch >= leftBytes && rightPitch >= rightBytes &&
        (leftPitch - leftBytes) / 32 <= 65535 && (rightPitch - rightBytes) / 32 <= 65535;
    if (!packed && !small) return false;
    const uint32_t tileRows = packed ? std::min<uint64_t>({rows, 4095, 65536 / width}) : 0;
    const uint64_t jobs = groups * (packed ? (rows - 1) / tileRows + 1 : rows);
    const uint32_t blocks = std::min<uint64_t>(jobs, small ? 8 : 40);
    submit("cat_rows", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(cat_rows)(blocks, stream, first.data_ptr(), second.data_ptr(),
            output.data_ptr(), groups, rows, leftBytes, rightBytes, leftGroup, rightGroup,
            leftPitch, rightPitch, tileRows);
    });
    return true;
}

bool skip(const Tensor &tensor) {
    return tensor.dim() == 1 && tensor.numel() == 0;
}

void generic(const Tensors &inputs, const Tensor &output, int64_t dim) {
    std::vector<int64_t> metadata;
    std::vector<int64_t> offsets;
    int64_t start = 0;
    for (const auto &input : inputs) {
        if (!input.numel()) continue;
        offsets.push_back(metadata.size());
        int64_t run = 1;
        int64_t outerRank = input.dim();
        while (outerRank > 0) {
            const int64_t axis = outerRank - 1;
            if (input.size(axis) > 1 && (input.stride(axis) != run || output.stride(axis) != run)) break;
            run *= input.size(axis);
            --outerRank;
        }
        metadata.insert(metadata.end(), {outerRank, run, start * output.stride(dim),
            static_cast<int64_t>(input.scalar_type()), static_cast<int64_t>(output.scalar_type()),
            static_cast<int64_t>(input.element_size()), static_cast<int64_t>(output.element_size())});
        for (int64_t axis = outerRank - 1; axis >= 0; --axis) {
            metadata.insert(metadata.end(), {input.size(axis), input.stride(axis), output.stride(axis)});
        }
        start += input.size(dim);
    }
    auto descriptors = at::tensor(at::ArrayRef<int64_t>(metadata), output.options().dtype(at::kLong));
    size_t index = 0;
    for (const auto &input : inputs) {
        if (!input.numel()) continue;
        const int64_t offset = offsets[index++];
        const int64_t run = metadata[offset + 1];
        const int64_t capacity = 16384 / std::max(input.element_size(), output.element_size());
        const int64_t tiles = (run - 1) / capacity + 1;
        const int64_t jobs = (input.numel() / run) * tiles;
        const uint32_t blocks = std::min<int64_t>(40, jobs);
        submit("cat_generic", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(cat_generic)(blocks, stream, input.data_ptr(), output.data_ptr(),
                descriptors.data_ptr(), offset, jobs, tiles, capacity);
        });
    }
}

Tensor run(const Tensors &tensors, int64_t dim) {
    TORCH_CHECK(!tensors.empty(), "cat expects a non-empty list of tensors");
    const auto &first = tensors.front();
    c10::DeviceGuard guard(first.device());
    const Tensor *reference = &first;
    for (const auto &tensor : tensors) {
        if (!skip(tensor)) {
            reference = &tensor;
            break;
        }
    }
    const int64_t rank = reference->dim();
    TORCH_CHECK(rank > 0, "zero-dimensional tensors cannot be concatenated");
    TORCH_CHECK_INDEX(dim >= -rank && dim < rank, "cat dimension out of range");
    if (dim < 0) dim += rank;
    auto shape = reference->sizes().vec();
    shape[dim] = 0;
    auto dtype = first.scalar_type();
    auto format = first.suggest_memory_format();
    for (const auto &tensor : tensors) {
        TORCH_CHECK(tensor.device() == first.device(), "cat requires inputs on the same device");
        TORCH_CHECK(tensor.dim() > 0, "zero-dimensional tensors cannot be concatenated");
        if (tensor.scalar_type() != dtype) dtype = c10::promoteTypes(dtype, tensor.scalar_type());
        if (tensor.suggest_memory_format() != format) format = at::MemoryFormat::Contiguous;
        if (skip(tensor)) continue;
        TORCH_CHECK(tensor.dim() == rank, "cat requires equal tensor ranks");
        for (int64_t axis = 0; axis < rank; ++axis) {
            TORCH_CHECK(axis == dim || tensor.size(axis) == shape[axis],
                        "cat sizes must match outside the concatenation dimension");
        }
        TORCH_CHECK(tensor.size(dim) <= std::numeric_limits<int64_t>::max() - shape[dim],
                    "cat dimension overflow");
        shape[dim] += tensor.size(dim);
    }
    auto output = at::empty(shape, first.options().dtype(dtype), format);
    if (!output.numel()) return output;
    if (tensors.size() == 2 && first.dim() == rank && tensors[1].dim() == rank &&
        !skip(first) && !skip(tensors[1]) && first.scalar_type() == tensors[1].scalar_type() &&
        output.is_contiguous()) {
        if (append(first, tensors[1], output, dim) || joinRows(first, tensors[1], output, dim)) return output;
    }
    generic(tensors, output, dim);
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("tensors"), pybind11::arg("dim") = 0);
}
