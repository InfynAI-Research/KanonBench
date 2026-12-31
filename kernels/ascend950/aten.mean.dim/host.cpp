#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <optional>
#include <vector>
#include "mean_types.h"
#include "aclrtlaunch_mean_grouped.h"
#include "aclrtlaunch_mean_single.h"
#include "aclrtlaunch_mean_small.h"
#include "aclrtlaunch_mean_stream.h"
#include "aclrtlaunch_mean_strided.h"

namespace {
namespace py = pybind11;

int32_t typeCode(at::ScalarType type)
{
    switch (type) {
        case at::kBool: return MEAN_BOOL;
        case at::kByte: return MEAN_U8;
        case at::kChar: return MEAN_I8;
        case at::kShort: return MEAN_I16;
        case at::kInt: return MEAN_I32;
        case at::kLong: return MEAN_I64;
        case at::kHalf: return MEAN_F16;
        case at::kBFloat16: return MEAN_BF16;
        case at::kFloat: return MEAN_F32;
        case at::kDouble: return MEAN_F64;
        case at::kComplexHalf: return MEAN_C16;
        case at::kComplexFloat: return MEAN_C32;
        case at::kComplexDouble: return MEAN_C64;
        case at::ScalarType::UInt16: return MEAN_U16;
        case at::ScalarType::UInt32: return MEAN_U32;
        case at::ScalarType::UInt64: return MEAN_U64;
        default: TORCH_CHECK(false, "Unsupported mean dtype ", type);
    }
}

template <class Launch>
void enqueue(const char* name, Launch launch)
{
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "Stream setup failed");
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

at::Tensor run(at::Tensor x, py::object dim, bool keepdim, std::optional<at::ScalarType> dtype)
{
    c10::DeviceGuard guard(x.device());
    auto outputType = dtype.value_or(x.scalar_type());
    TORCH_CHECK(outputType != at::kDouble && outputType != at::kComplexDouble &&
                x.scalar_type() != at::kDouble && x.scalar_type() != at::kComplexDouble,
                "Native FP64 arithmetic is unavailable on this AscendC target");
    TORCH_CHECK(at::isFloatingType(outputType) || at::isComplexType(outputType),
                "mean requires a floating point or complex output dtype");
    int64_t rank = x.dim();
    std::vector<int64_t> axes;
    if (py::isinstance<py::int_>(dim)) axes.push_back(dim.cast<int64_t>());
    else if (!dim.is_none()) axes = dim.cast<std::vector<int64_t>>();
    bool lastAxis = rank > 0 && ((axes.size() == 1 && (axes[0] == -1 || axes[0] == rank - 1)) ||
                                (rank == 1 && axes.empty()));
    if (x.scalar_type() == at::kFloat && outputType == at::kFloat && x.is_contiguous() &&
        lastAxis && x.size(-1) > 0 && !x.is_neg()) {
        int64_t width = x.size(-1);
        int64_t rows = x.numel() / width;
        bool small = x.numel() <= 8192 && width % 64 == 0 &&
                     (reinterpret_cast<uintptr_t>(x.data_ptr()) & 31) == 0;
        if (small || x.numel() > 8192) {
            auto shape = x.sizes().vec();
            if (keepdim) shape.back() = 1;
            else shape.pop_back();
            auto output = at::empty(shape, x.options());
            if (!rows) return output;
            uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(rows, 56));
            float inverse = 1.0f / static_cast<float>(width);
            if (small) {
                if (rows == 1) {
                    enqueue("mean_single", [=](aclrtStream stream) {
                        return ACLRT_LAUNCH_KERNEL(mean_single)(1, stream, x.data_ptr(), output.data_ptr(),
                            static_cast<uint32_t>(width), inverse);
                    });
                    return output;
                }
                if (rows % 8 == 0) {
                    enqueue("mean_grouped", [=](aclrtStream stream) {
                        return ACLRT_LAUNCH_KERNEL(mean_grouped)(static_cast<uint32_t>(rows / 8), stream,
                            x.data_ptr(), output.data_ptr(), static_cast<uint32_t>(width), inverse);
                    });
                    return output;
                }
                enqueue("mean_small", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(mean_small)(blocks, stream, x.data_ptr(), output.data_ptr(),
                        static_cast<uint32_t>(rows), static_cast<uint32_t>(width), inverse);
                });
            } else {
                enqueue("mean_stream", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(mean_stream)(blocks, stream, x.data_ptr(), output.data_ptr(),
                        rows, width, inverse);
                });
            }
            return output;
        }
    }
    int64_t logicalRank = std::max<int64_t>(1, rank);
    std::vector<bool> reduced(logicalRank, axes.empty());
    for (auto axis : axes) {
        TORCH_CHECK_INDEX(axis >= -logicalRank && axis < logicalRank, "Dimension out of range");
        if (axis < 0) axis += logicalRank;
        TORCH_CHECK(!reduced[axis], "Dimension ", axis, " appears multiple times");
        reduced[axis] = true;
    }
    std::vector<int64_t> shape;
    std::vector<int64_t> meta;
    for (int64_t axis = 0; axis < rank; ++axis) {
        if (!reduced[axis]) shape.push_back(x.size(axis));
        else if (keepdim) shape.push_back(1);
    }
    auto output = at::empty(shape, x.options().dtype(outputType));
    int64_t count = output.numel();
    if (!count) return output;
    int64_t domain = x.numel() / count;
    int32_t kept = 0;
    for (int group = 0; group < 2; ++group) {
        for (int64_t axis = rank - 1; axis >= 0; --axis) {
            if (reduced[axis] != static_cast<bool>(group) || x.size(axis) == 1) continue;
            meta.push_back(x.size(axis));
            meta.push_back(x.stride(axis));
            if (!group) ++kept;
        }
    }
    int32_t dimensions = static_cast<int32_t>(meta.size() / 2);
    std::array<int64_t, 8> direct{};
    at::Tensor metadata;
    if (dimensions <= 4) std::copy(meta.begin(), meta.end(), direct.begin());
    else metadata = at::tensor(at::ArrayRef<int64_t>(meta), x.options().dtype(at::kLong));
    int32_t inputCode = typeCode(x.scalar_type());
    int32_t outputCode = typeCode(outputType);
    int32_t flags = (x.is_conj() ? 1 : 0) | (x.is_neg() ? 2 : 0);
    uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(56, 1 + (count - 1) / 64));
    enqueue("mean_strided", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(mean_strided)(blocks, stream, x.data_ptr(), output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, count, domain, inputCode, outputCode,
            dimensions, kept, flags, direct[0], direct[1], direct[2], direct[3],
            direct[4], direct[5], direct[6], direct[7]);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("dim") = pybind11::none(),
               pybind11::arg("keepdim") = false, pybind11::kw_only(), pybind11::arg("dtype") = pybind11::none());
}
