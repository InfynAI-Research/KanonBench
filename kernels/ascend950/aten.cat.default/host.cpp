#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_cat_stream.h"
#include "aclrtlaunch_cat_rows.h"
#include "aclrtlaunch_cat_compact.h"
#include "aclrtlaunch_cat_general.h"
#include "config.h"
#include "types.h"

namespace {
using Tensor = at::Tensor;
using Tensors = std::vector<Tensor>;

int64_t typeCode(at::ScalarType type) {
    switch (type) {
        case at::kBool: return CatBool;
        case at::kByte: return CatByte;
        case at::kChar: return CatChar;
        case at::kShort: return CatShort;
        case at::kInt: return CatInt;
        case at::kLong: return CatLong;
        case at::kHalf: return CatHalf;
        case at::kBFloat16: return CatBFloat;
        case at::kFloat: return CatFloat;
        case at::kDouble: return CatDouble;
        case at::kComplexHalf: return CatComplexHalf;
        case at::kComplexFloat: return CatComplexFloat;
        case at::kComplexDouble: return CatComplexDouble;
        case at::ScalarType::UInt16: return CatUInt16;
        case at::ScalarType::UInt32: return CatUInt32;
        case at::ScalarType::UInt64: return CatUInt64;
        default: TORCH_CHECK(false, "Unsupported cat promotion type ", type);
    }
}

bool skipped(const Tensor &input) {
    return input.dim() == 1 && input.numel() == 0;
}

bool affine(const Tensor &input, int64_t begin, int64_t end, int64_t &pitch) {
    int64_t count = 1;
    for (int64_t dim = end - 1; dim >= begin; --dim) {
        if (input.size(dim) == 1) continue;
        if (count == 1) pitch = input.stride(dim) * input.element_size();
        if (input.stride(dim) * input.element_size() != count * pitch) return false;
        count *= input.size(dim);
    }
    return true;
}

bool suffix(const Tensor &input, int64_t axis, int64_t &bytes) {
    int64_t elements = 1;
    for (int64_t dim = input.dim() - 1; dim >= axis; --dim) {
        if (input.size(dim) > 1 && input.stride(dim) != elements) return false;
        elements *= input.size(dim);
    }
    bytes = elements * input.element_size();
    return true;
}

template <typename Launch>
void enqueue(const char *name, Launch launch) {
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

int64_t ceilDiv(int64_t value, int64_t divisor) {
    return (value - 1) / divisor + 1;
}

bool pairLaunch(Tensor first, Tensor second, Tensor output, int64_t axis) {
    if (!first.numel() || !second.numel() || first.scalar_type() != second.scalar_type() ||
        !output.is_contiguous()) return false;
    int64_t firstBytes, secondBytes;
    if (!suffix(first, axis, firstBytes) || !suffix(second, axis, secondBytes)) return false;
    const int64_t rowBytes = firstBytes + secondBytes;
    const int64_t groups = first.numel() / (firstBytes / first.element_size());
    const auto addresses = reinterpret_cast<uintptr_t>(first.data_ptr()) |
                           reinterpret_cast<uintptr_t>(second.data_ptr()) |
                           reinterpret_cast<uintptr_t>(output.data_ptr());
    const bool aligned = ((addresses | firstBytes | secondBytes) & 31) == 0;
    int64_t firstPitch = firstBytes, secondPitch = secondBytes;
    if (axis + 1 < first.dim() && aligned && rowBytes > KANON_TUNE_TILE_BYTES &&
        affine(first, 0, axis, firstPitch) && affine(second, 0, axis, secondPitch) &&
        ((firstPitch | secondPitch) & 31) == 0) {
        const int64_t firstTiles = ceilDiv(firstBytes, KANON_TUNE_TILE_BYTES);
        const int64_t secondTiles = ceilDiv(secondBytes, KANON_TUNE_TILE_BYTES);
        const int64_t tasks = groups * (firstTiles + (secondTiles == 1 ? 0 : secondTiles));
        const uint32_t blocks = std::min<int64_t>(tasks, KANON_TUNE_CORE_COUNT);
        enqueue("cat_stream", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(cat_stream)(blocks, stream, first.data_ptr(), second.data_ptr(),
                output.data_ptr(), firstBytes, secondBytes, groups, firstPitch, secondPitch);
        });
        return true;
    }
    if (groups == 1 && rowBytes <= 65535) {
        enqueue("cat_compact", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(cat_compact)(1, stream, first.data_ptr(), second.data_ptr(),
                output.data_ptr(), firstBytes, secondBytes, groups);
        });
        return true;
    }
    if (axis + 1 != first.dim()) return false;
    if (aligned && rowBytes <= 65536) {
        int64_t split = axis;
        int64_t runRows = 1;
        for (int64_t dim = axis - 1; dim >= 0; --dim) {
            if (first.size(dim) > 1) {
                const int64_t leftStride = first.stride(dim) * first.element_size();
                const int64_t rightStride = second.stride(dim) * second.element_size();
                if (runRows == 1) {
                    firstPitch = leftStride;
                    secondPitch = rightStride;
                }
                if (firstPitch * runRows != leftStride || secondPitch * runRows != rightStride) break;
                runRows *= first.size(dim);
            }
            split = dim;
        }
        int64_t firstRun = 0, secondRun = 0;
        if (firstPitch < firstBytes || secondPitch < secondBytes ||
            firstPitch - firstBytes > 65535 * 32 || secondPitch - secondBytes > 65535 * 32 ||
            !affine(first, 0, split, firstRun) || !affine(second, 0, split, secondRun) ||
            ((firstPitch | secondPitch | firstRun | secondRun) & 31)) return false;
        const int64_t runs = groups / runRows;
        const int64_t slabRows = std::min<int64_t>({4095, 65536 / rowBytes, runRows});
        const uint32_t blocks = std::min<int64_t>(56, runs * ceilDiv(runRows, slabRows));
        enqueue("cat_rows", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(cat_rows)(blocks, stream, first.data_ptr(), second.data_ptr(),
                output.data_ptr(), firstBytes, secondBytes, firstPitch, secondPitch, runs, runRows,
                firstRun, secondRun, slabRows);
        });
        return true;
    }
    if (first.element_size() == 2 && rowBytes <= 512 && first.is_contiguous() && second.is_contiguous()) {
        const uint32_t blocks = std::min<int64_t>(56, ceilDiv(groups, 256));
        enqueue("cat_compact", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(cat_compact)(blocks, stream, first.data_ptr(), second.data_ptr(),
                output.data_ptr(), firstBytes, secondBytes, groups);
        });
        return true;
    }
    return false;
}

Tensor cat(Tensors tensors, int64_t dim) {
    TORCH_CHECK(!tensors.empty(), "cat expects a non-empty list");
    const auto &first = tensors.front();
    c10::DeviceGuard guard(first.device());
    const auto valid = std::find_if_not(tensors.begin(), tensors.end(), skipped);
    const int64_t rank = valid == tensors.end() ? 1 : valid->dim();
    TORCH_CHECK(rank > 0, "cat does not accept scalar tensors");
    TORCH_CHECK(dim >= -rank && dim < rank, "cat dimension out of range");
    const int64_t axis = dim < 0 ? dim + rank : dim;
    auto shape = valid == tensors.end() ? first.sizes().vec() : valid->sizes().vec();
    shape[axis] = 0;
    auto dtype = first.scalar_type();
    auto format = first.suggest_memory_format();
    for (const auto &input : tensors) {
        TORCH_CHECK(!input.is_neg() && !input.is_conj(), "expected materialized operands");
        TORCH_CHECK(input.device() == first.device(), "cat inputs must share a device");
        dtype = c10::promoteTypes(dtype, input.scalar_type());
        if (input.suggest_memory_format() != format) format = at::MemoryFormat::Contiguous;
        if (skipped(input)) continue;
        TORCH_CHECK(input.dim() == rank, "cat input ranks differ");
        for (int64_t index = 0; index < rank; ++index) {
            TORCH_CHECK(index == axis || input.size(index) == shape[index], "cat input sizes differ");
        }
        TORCH_CHECK(input.size(axis) <= INT64_MAX - shape[axis], "cat dimension overflow");
        shape[axis] += input.size(axis);
    }
    auto output = at::empty(shape, first.options().dtype(dtype).memory_format(format));
    if (!output.numel()) return output;
    if (tensors.size() == 2 && pairLaunch(first, tensors[1], output, axis)) return output;
    std::vector<int64_t> meta(shape.begin(), shape.end());
    meta.insert(meta.end(), output.strides().begin(), output.strides().end());
    int64_t prefix = 0;
    int64_t inner = 1;
    for (int64_t index = axis + 1; index < rank; ++index) inner *= shape[index];
    const int64_t outputType = typeCode(dtype);
    for (const auto &input : tensors) {
        if (!input.numel()) continue;
        TORCH_CHECK((outputType != CatDouble && outputType != CatComplexDouble) ||
                    input.scalar_type() == dtype, "FP64 widening requires a native conversion path");
        prefix += input.size(axis);
        meta.insert(meta.end(), {prefix, reinterpret_cast<int64_t>(input.data_ptr()),
                                  typeCode(input.scalar_type()), input.element_size()});
        meta.insert(meta.end(), input.strides().begin(), input.strides().end());
    }
    auto metadata = at::tensor(at::ArrayRef<int64_t>(meta), first.options().dtype(at::kLong));
    const uint32_t blocks = std::min<int64_t>(56, ceilDiv(output.numel(), 1024));
    enqueue("cat_general", [=, owners = std::move(tensors)](aclrtStream stream) {
        static_cast<void>(owners);
        return ACLRT_LAUNCH_KERNEL(cat_general)(blocks, stream, metadata.data_ptr(), output.data_ptr(),
            rank, axis, output.numel(), inner, outputType, output.element_size());
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("cat", &cat, pybind11::arg("tensors"), pybind11::arg("dim") = 0);
}
