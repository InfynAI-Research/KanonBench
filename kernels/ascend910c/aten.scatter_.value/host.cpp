#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <cstdint>
#include <cstring>
#include "aclrtlaunch_singleton_fill.h"
#include "aclrtlaunch_singleton_fill_packed.h"
#include "aclrtlaunch_strided_scatter.h"

using ScalarBytes = std::array<uint64_t, 2>;

template <typename Value>
static ScalarBytes encode(Value value) {
    ScalarBytes bytes{};
    static_assert(sizeof(value) <= sizeof(bytes));
    std::memcpy(bytes.data(), &value, sizeof(value));
    return bytes;
}

static ScalarBytes convertScalar(at::ScalarType dtype, const at::Scalar& value) {
    switch (dtype) {
        case at::kBool: return encode(value.toBool());
        case at::kByte: return encode(value.toByte());
        case at::kChar: return encode(value.toChar());
        case at::kShort: return encode(value.toShort());
        case at::kInt: return encode(value.toInt());
        case at::kLong: return encode(value.toLong());
        case at::kHalf: return encode(value.toHalf());
        case at::kBFloat16: return encode(value.toBFloat16());
        case at::kFloat: return encode(value.toFloat());
        case at::kDouble: return encode(value.toDouble());
        case at::kComplexFloat: return encode(value.toComplexFloat());
        case at::kComplexDouble: return encode(value.toComplexDouble());
        case at::kComplexHalf: return encode(value.to<c10::complex<c10::Half>>());
        case at::kUInt16: return encode(value.to<uint16_t>());
        case at::kUInt32: return encode(value.to<uint32_t>());
        case at::kUInt64: return encode(value.to<uint64_t>());
        default: TORCH_CHECK(false, "Unsupported scatter destination dtype: ", dtype);
    }
}

template <typename Launch>
static void enqueue(const char* name, Launch launch) {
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

static void scatterFallback(at::Tensor self, int64_t dim, at::Tensor index, const at::Scalar& value) {
    const int64_t rank = std::max<int64_t>(self.dim(), 1);
    TORCH_CHECK(rank == std::max<int64_t>(index.dim(), 1), "Scatter rank mismatch");
    TORCH_CHECK(index.scalar_type() == at::kLong || index.scalar_type() == at::kInt,
                "Scatter requires integer indices");
    const int64_t axisSize = self.dim() ? self.size(dim) : 1;
    const int64_t axisCount = index.dim() ? index.size(dim) : 1;
    const int64_t axisDstStride = self.dim() ? self.stride(dim) : 0;
    const int64_t axisIdxStride = index.dim() ? index.stride(dim) : 0;
    const int64_t slices = index.numel() / axisCount;
    const uint32_t blocks = self.is_non_overlapping_and_dense() ? std::min<int64_t>(48, slices) : 1;
    const auto scalar = convertScalar(self.scalar_type(), value);
    std::array<int64_t, 12> args{};
    std::vector<int64_t> meta;
    if (rank > 5) meta.resize(3 * (rank - 1));
    auto descriptors = rank > 5 ? meta.data() : args.data();
    int64_t position = 0;
    for (int64_t axis = 0; axis < rank; ++axis) {
        if (axis == dim) continue;
        TORCH_CHECK(index.size(axis) <= self.size(axis), "Scatter index shape exceeds destination");
        descriptors[position++] = index.size(axis);
        descriptors[position++] = self.stride(axis);
        descriptors[position++] = index.stride(axis);
    }
    at::Tensor metadata;
    if (!meta.empty()) {
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), self.options().dtype(at::kLong));
    }
    enqueue("strided_scatter", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(strided_scatter)(
            blocks, stream, self.data_ptr(), index.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr,
            scalar[0], scalar[1], self.element_size(), index.element_size(),
            slices, axisSize, axisCount, axisDstStride, axisIdxStride, rank - 1,
            args[0], args[1], args[2], args[3], args[4], args[5],
            args[6], args[7], args[8], args[9], args[10], args[11]);
    });
}

static at::Scalar parseScalar(pybind11::handle input) {
    if (PyBool_Check(input.ptr())) return at::Scalar(input.ptr() == Py_True);
    if (PyLong_Check(input.ptr())) {
        int overflow = 0;
        const auto integer = PyLong_AsLongLongAndOverflow(input.ptr(), &overflow);
        if (overflow > 0) return at::Scalar(input.cast<uint64_t>());
        TORCH_CHECK(!overflow, "Scatter scalar is below int64 range");
        return at::Scalar(static_cast<int64_t>(integer));
    }
    if (PyComplex_Check(input.ptr())) {
        const auto number = PyComplex_AsCComplex(input.ptr());
        return at::Scalar(c10::complex<double>(number.real, number.imag));
    }
    return at::Scalar(input.cast<double>());
}

static at::Tensor scatterValue(at::Tensor self, int64_t dim, at::Tensor index, pybind11::object input) {
    const int64_t rank = std::max<int64_t>(self.dim(), 1);
    if (dim < 0) dim += rank;
    TORCH_CHECK(dim >= 0 && dim < rank, "Scatter dimension out of range");
    if (index.numel() == 0) return self;
    const auto value = parseScalar(input);
    TORCH_CHECK(self.device() == index.device(), "Scatter tensors must share a device");
    c10::DeviceGuard guard(self.device());
    if (self.scalar_type() == at::kFloat && index.scalar_type() == at::kLong &&
        self.is_contiguous() && self.sizes().equals(index.sizes()) &&
        (self.dim() == 0 || self.size(dim) == 1)) {
        const int64_t count = self.numel();
        const float fill = value.toFloat();
        const uint32_t blocks = std::min<int64_t>(48, (count - 1) / 4096 + 1);
        if (count <= UINT32_MAX) {
            uint32_t bits;
            static_assert(sizeof(bits) == sizeof(fill));
            std::memcpy(&bits, &fill, sizeof(bits));
            const uint64_t packed = (static_cast<uint64_t>(count - 1) << 32) | bits;
            enqueue("singleton_fill_packed", [self, packed, blocks](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(singleton_fill_packed)(blocks, stream, self.data_ptr(), packed);
            });
        } else {
            enqueue("singleton_fill", [self, count, fill, blocks](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(singleton_fill)(blocks, stream, self.data_ptr(), count, fill);
            });
        }
    } else {
        scatterFallback(self, dim, index, value);
    }
    return self;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("scatter_value", &scatterValue, pybind11::arg("self"), pybind11::arg("dim"),
               pybind11::arg("index"), pybind11::arg("value"));
}
