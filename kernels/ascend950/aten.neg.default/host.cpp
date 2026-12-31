#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <vector>
#include "aclrtlaunch_neg_rows.h"
#include "aclrtlaunch_neg_dense.h"
#include "aclrtlaunch_neg_stream.h"
#include "aclrtlaunch_neg_indexed.h"

namespace {
constexpr int64_t maxCores = 56;
constexpr int64_t tileBytes = 16384;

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

bool aligned(const at::Tensor& tensor) {
    return (reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 31) == 0;
}

bool regularRows(const at::Tensor& input, int64_t& rows, int64_t& width, int64_t& pitch) {
    int64_t axis = input.dim() - 1;
    while (axis >= 0 && input.size(axis) == 1) --axis;
    if (axis < 0 || input.stride(axis) != 1) return false;
    width = input.size(axis--);
    if (width % 16 || width / 16 > 65535) return false;
    rows = 1;
    pitch = width;
    for (; axis >= 0; --axis) {
        if (input.size(axis) == 1) continue;
        if (rows == 1) {
            pitch = input.stride(axis);
            if (pitch < width || pitch % 16 || (pitch - width) / 16 > 65535) return false;
        } else if (input.stride(axis) != pitch * rows) {
            return false;
        }
        rows *= input.size(axis);
    }
    return rows <= 4095;
}

struct Layout {
    std::array<int64_t, 8> local{};
    at::Tensor extra;
    int64_t rank = 0;
};

Layout describe(const at::Tensor& input, bool dense) {
    Layout layout;
    if (dense) {
        layout.local[0] = input.numel();
        layout.local[1] = 1;
        layout.rank = 1;
        return layout;
    }
    std::vector<int64_t> meta;
    for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
        if (input.size(axis) == 1) continue;
        if (!meta.empty() && static_cast<__int128>(meta.back()) * meta[meta.size() - 2] == input.stride(axis)) {
            meta[meta.size() - 2] *= input.size(axis);
        } else {
            meta.push_back(input.size(axis));
            meta.push_back(input.stride(axis));
        }
    }
    layout.rank = meta.size() / 2;
    std::copy_n(meta.begin(), std::min(meta.size(), layout.local.size()), layout.local.begin());
    if (meta.size() > layout.local.size()) {
        layout.extra = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    }
    return layout;
}

at::Tensor run(const at::Tensor& input) {
    c10::DeviceGuard guard(input.device());
    const auto dtype = input.scalar_type();
    TORCH_CHECK(dtype != at::kBool, "Negation is unsupported for bool tensors");
    const int64_t count = input.numel();
    const bool dense = input.is_non_overlapping_and_dense();
    auto output = dense ? at::empty_strided(input.sizes(), input.strides(), input.options())
                        : at::empty(input.sizes(), input.options());
    if (!count) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const bool plain = !input.is_neg() && !input.is_conj();
    if (plain && dtype == at::kBFloat16 && count <= tileBytes / 2 &&
        aligned(input) && aligned(output) && output.is_contiguous()) {
        int64_t rows, width, pitch;
        if (regularRows(input, rows, width, pitch)) {
            uint32_t cores = std::min({maxCores, rows, (count + 1023) / 1024});
            const uint32_t rowsPerCore = rows % cores == 0 ? static_cast<uint32_t>(rows / cores) : 0;
            enqueue("neg_rows", stream, [=]() {
                return ACLRT_LAUNCH_KERNEL(neg_rows)(cores, stream, input.data_ptr(), output.data_ptr(),
                    static_cast<uint32_t>(rows), static_cast<uint32_t>(width), static_cast<uint32_t>(pitch),
                    rowsPerCore);
            });
            return output;
        }
    }
    if (plain && dtype == at::kFloat && count <= tileBytes / 4 && input.is_contiguous()) {
        uint32_t padded = count % 8 != 0 || !aligned(input) || !aligned(output);
        enqueue("neg_dense", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(neg_dense)(1, stream, input.data_ptr(), output.data_ptr(),
                static_cast<uint32_t>(count), padded);
        });
        return output;
    }
    auto layout = describe(input, dense);
    auto dims = layout.local;
    if (plain && dtype == at::kBFloat16 && layout.rank >= 2 && dims[1] == 1 &&
        dims[0] <= tileBytes / 2 && dims[0] % 16 == 0 && dims[3] >= dims[0] &&
        dims[3] % 16 == 0 && (dims[3] - dims[0]) / 16 <= 65535 && aligned(input) && aligned(output)) {
        bool outerAligned = true;
        for (int64_t axis = 0; axis < input.dim(); ++axis) {
            if (input.size(axis) > 1 && input.stride(axis) != 1 && input.stride(axis) % 16) {
                outerAligned = false;
            }
        }
        if (outerAligned && layout.rank <= 4 && (layout.rank < 3 || dims[5] % 16 == 0) &&
            (layout.rank < 4 || dims[7] % 16 == 0)) {
            int64_t rows = count / dims[0];
            uint32_t cores = std::min(maxCores, rows);
            enqueue("neg_stream", stream, [=]() {
                return ACLRT_LAUNCH_KERNEL(neg_stream)(cores, stream, input.data_ptr(), output.data_ptr(),
                    rows, dims[0], dims[2], dims[3], dims[4], dims[5], dims[7]);
            });
            return output;
        }
    }
    uint32_t kind;
    switch (dtype) {
        case at::kByte: case at::kChar: kind = 0; break;
        case at::kShort: kind = 1; break;
        case at::kInt: kind = 2; break;
        case at::kLong: kind = 3; break;
        case at::kHalf: case at::kBFloat16: kind = 4; break;
        case at::kFloat: kind = 5; break;
        case at::kDouble: kind = 6; break;
        case at::kComplexHalf: kind = 7; break;
        case at::kComplexFloat: kind = 8; break;
        case at::kComplexDouble: kind = 9; break;
        default: TORCH_CHECK(false, "Unsupported negation dtype: ", dtype);
    }
    uint32_t flags = static_cast<uint32_t>(input.is_neg()) | (static_cast<uint32_t>(input.is_conj()) << 1);
    uint32_t cores = std::min(maxCores, 1 + (count - 1) / 256);
    enqueue("neg_indexed", stream, [=]() {
        return ACLRT_LAUNCH_KERNEL(neg_indexed)(cores, stream, input.data_ptr(), output.data_ptr(),
            layout.extra.defined() ? layout.extra.data_ptr() : input.data_ptr(), count, layout.rank, kind, flags,
            dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], dims[6], dims[7]);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"));
}
