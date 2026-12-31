#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/Scalar.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>
#include "aclrtlaunch_scatter_one.h"
#include "aclrtlaunch_scatter_fill.h"
#include "aclrtlaunch_scatter_strided.h"

namespace py = pybind11;

static at::Scalar parse_scalar(const py::object &value) {
    if (py::isinstance<py::bool_>(value)) return at::Scalar(value.cast<bool>());
    if (py::isinstance<py::int_>(value)) {
        int overflow = 0;
        const auto integer = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
        if (overflow > 0) return at::Scalar(value.cast<uint64_t>());
        TORCH_CHECK(overflow == 0, "integer scalar is out of range");
        return at::Scalar(static_cast<int64_t>(integer));
    }
    if (PyComplex_Check(value.ptr())) {
        return at::Scalar(c10::complex<double>(PyComplex_RealAsDouble(value.ptr()),
                                               PyComplex_ImagAsDouble(value.ptr())));
    }
    return at::Scalar(value.cast<double>());
}

static std::array<uint64_t, 2> encode_scalar(at::ScalarType type, const at::Scalar &value) {
    std::array<uint64_t, 2> words{};
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::kHalf, at::kBFloat16, at::kBool, type,
                                            "scatter_scalar", [&] {
        const auto converted = value.to<scalar_t>();
        std::memcpy(words.data(), &converted, sizeof(converted));
    });
    return words;
}

template <typename Launch>
static void enqueue(const char *name, aclrtStream stream, Launch launch) {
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

static at::Tensor run(at::Tensor self, int64_t dim, at::Tensor index, py::object value) {
    const int64_t rank = std::max<int64_t>(self.dim(), 1);
    TORCH_CHECK(dim >= -rank && dim < rank, "scatter dimension out of bounds");
    if (dim < 0) dim += rank;
    if (index.numel() == 0) return self;
    TORCH_CHECK(self.device() == index.device(), "scatter tensors must share a device");
    const bool fill = self.scalar_type() == at::kFloat && index.scalar_type() == at::kLong &&
        self.is_contiguous() && index.is_contiguous() &&
        (self.dim() == 2 && index.dim() == 2
            ? self.size(dim) == 1 && index.size(dim) == 1 && self.size(1 - dim) == index.size(1 - dim)
            : (self.dim() == 0 || self.size(dim) == 1) && self.sizes().equals(index.sizes()));
    c10::DeviceGuard guard(self.device());
    const auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const auto scalar = parse_scalar(value);
    if (fill) {
        const float converted = scalar.toFloat();
        const int64_t count = self.numel();
        if (count == 1) {
            enqueue("scatter_one", stream, [self, stream, converted] {
                return ACLRT_LAUNCH_KERNEL(scatter_one)(1, stream, self.data_ptr(), converted);
            });
        } else {
            const uint32_t blocks = std::min<int64_t>(56, 1 + (count - 1) / 4096);
            enqueue("scatter_fill", stream, [self, stream, blocks, count, converted] {
                return ACLRT_LAUNCH_KERNEL(scatter_fill)(blocks, stream, self.data_ptr(), count, converted);
            });
        }
        return self;
    }

    TORCH_CHECK(index.scalar_type() == at::kLong || index.scalar_type() == at::kInt,
                "scatter index must be int64 or int32");
    TORCH_CHECK(std::max<int64_t>(index.dim(), 1) == rank, "scatter rank mismatch");
    const int64_t axisLength = index.dim() ? index.size(dim) : 1;
    const int64_t axisIndexStride = index.dim() ? index.stride(dim) : 0;
    const int64_t axisDestinationStride = self.dim() ? self.stride(dim) : 0;
    const int64_t lines = index.numel() / axisLength;
    const uint32_t blocks = self.is_non_overlapping_and_dense() ? std::min<int64_t>(56, lines) : 1;
    const uint32_t indexWidth = index.element_size();
    const uint32_t width = self.element_size();
    const auto words = encode_scalar(self.scalar_type(), scalar);
    std::array<int64_t, 9> args{};
    std::vector<int64_t> meta;
    const int64_t dimensions = rank - 1;
    if (dimensions > 3) meta.resize(3 * dimensions);
    auto fields = dimensions > 3 ? meta.data() : args.data();
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
        if (axis == dim) continue;
        TORCH_CHECK(index.size(axis) <= self.size(axis), "scatter index extent exceeds destination");
        *fields++ = index.size(axis);
        *fields++ = self.stride(axis);
        *fields++ = index.stride(axis);
    }
    at::Tensor metadata;
    if (dimensions > 3) {
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), self.options().dtype(at::kLong));
    }
    enqueue("scatter_strided", stream, [=] {
        return ACLRT_LAUNCH_KERNEL(scatter_strided)(
            blocks, stream, self.data_ptr(), index.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, lines, axisLength,
            axisDestinationStride, axisIndexStride, dimensions, indexWidth, width, words[0], words[1],
            args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7], args[8]);
    });
    return self;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, py::arg("self"), py::arg("dim"), py::arg("index"), py::arg("value"));
}
