#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <cstdint>
#include <cstring>
#include "aclrtlaunch_masked_tiny.h"
#include "aclrtlaunch_masked_tiny_full_1.h"
#include "aclrtlaunch_masked_tiny_full_2.h"
#include "aclrtlaunch_masked_tiny_full_3.h"
#include "aclrtlaunch_masked_tiny_full_4.h"
#include "aclrtlaunch_masked_stream.h"
#include "aclrtlaunch_masked_strided.h"

namespace {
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

std::array<uint64_t, 2> convertFill(const at::Scalar &value, at::ScalarType dtype) {
    std::array<uint64_t, 2> bits{};
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::kBool, at::kHalf, at::kBFloat16, dtype, "masked_fill_scalar", [&] {
        auto converted = value.to<scalar_t>();
        std::memcpy(bits.data(), &converted, sizeof(converted));
    });
    return bits;
}

at::Scalar parseScalar(pybind11::handle object) {
    if (PyBool_Check(object.ptr())) return at::Scalar(object.ptr() == Py_True);
    if (PyLong_Check(object.ptr())) {
        int overflow = 0;
        auto integer = PyLong_AsLongLongAndOverflow(object.ptr(), &overflow);
        if (overflow > 0) return at::Scalar(object.cast<uint64_t>());
        if (overflow < 0) throw std::overflow_error("integer fill is out of range");
        return at::Scalar(static_cast<int64_t>(integer));
    }
    if (PyComplex_Check(object.ptr())) {
        auto number = PyComplex_AsCComplex(object.ptr());
        return at::Scalar(c10::complex<double>(number.real, number.imag));
    }
    return at::Scalar(object.cast<double>());
}

at::Tensor run(const at::Tensor &x, const at::Tensor &mask, pybind11::handle scalar) {
    const auto value = parseScalar(scalar);
    TORCH_CHECK(mask.scalar_type() == at::kBool, "masked_fill requires a boolean mask");
    TORCH_CHECK(x.device() == mask.device(), "input and mask must share a device");
    c10::DeviceGuard guard(x.device());
    const bool fp32 = x.scalar_type() == at::kFloat;
    const bool dense = x.is_contiguous();
    const bool denseMask = mask.is_contiguous();
    const int64_t elements = x.numel();
    if (fp32 && dense && denseMask && elements > 0 && elements <= 256 && x.sizes().equals(mask.sizes())) {
        float fill = value.toFloat();
        auto output = at::empty(x.sizes(), x.options());
        if (elements % 64 == 0 &&
                ((reinterpret_cast<uintptr_t>(x.data_ptr()) | reinterpret_cast<uintptr_t>(mask.data_ptr()) |
                  reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0) {
            const uint32_t vectors = static_cast<uint32_t>(elements / 64);
            enqueue("masked_tiny_full", [=](aclrtStream stream) {
                switch (vectors) {
                    case 1:
                        return ACLRT_LAUNCH_KERNEL(masked_tiny_full_1)(1, stream, x.data_ptr(),
                                mask.data_ptr(), output.data_ptr(), fill);
                    case 2:
                        return ACLRT_LAUNCH_KERNEL(masked_tiny_full_2)(1, stream, x.data_ptr(),
                                mask.data_ptr(), output.data_ptr(), fill);
                    case 3:
                        return ACLRT_LAUNCH_KERNEL(masked_tiny_full_3)(1, stream, x.data_ptr(),
                                mask.data_ptr(), output.data_ptr(), fill);
                    default:
                        return ACLRT_LAUNCH_KERNEL(masked_tiny_full_4)(1, stream, x.data_ptr(),
                                mask.data_ptr(), output.data_ptr(), fill);
                }
            });
            return output;
        }
        enqueue("masked_tiny", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(masked_tiny)(1, stream, x.data_ptr(), mask.data_ptr(),
                    output.data_ptr(), static_cast<uint32_t>(elements), fill);
        });
        return output;
    }

    int64_t rank = std::max(x.dim(), mask.dim());
    std::vector<int64_t> shape(rank), xs(rank), ms(rank);
    bool suffix = denseMask;
    bool seenMask = false;
    bool sameInput = true;
    for (int64_t axis = 0; axis < rank; ++axis) {
        int64_t xa = axis + x.dim() - rank;
        int64_t ma = axis + mask.dim() - rank;
        int64_t xsize = xa < 0 ? 1 : x.size(xa);
        int64_t msize = ma < 0 ? 1 : mask.size(ma);
        TORCH_CHECK(xsize == msize || xsize == 1 || msize == 1, "incompatible masked_fill shapes");
        shape[axis] = xsize == 1 ? msize : xsize;
        xs[axis] = xsize == 1 ? 0 : x.stride(xa);
        ms[axis] = msize == 1 ? 0 : mask.stride(ma);
        sameInput &= shape[axis] == xsize;
        seenMask |= msize != 1;
        if (seenMask && msize != shape[axis]) suffix = false;
    }
    auto bits = convertFill(value, x.scalar_type());
    auto output = at::empty(shape, x.options());
    int64_t total = output.numel();
    if (!total) return output;
    int64_t period = mask.numel();
    std::vector<int64_t> rows;
    if (fp32 && suffix && sameInput && !dense && rank && xs.back() == 0 &&
            shape.back() <= 8192 && shape.back() % 8 == 0 && period % shape.back() == 0) {
        for (int64_t axis = rank - 2; axis >= 0; --axis) {
            if (shape[axis] > 1) rows.push_back(axis);
        }
    }
    bool repeatRows = !rows.empty() && rows.size() <= 3;
    if (fp32 && suffix && sameInput && (dense || repeatRows)) {
        float fill = value.toFloat();
        uint32_t width = repeatRows ? shape.back() : 0;
        int64_t innerRows = repeatRows ? shape[rows[0]] : 1;
        int64_t middleRows = rows.size() >= 2 ? shape[rows[1]] : 1;
        int64_t innerStride = repeatRows ? xs[rows[0]] : 0;
        int64_t middleStride = rows.size() >= 2 ? xs[rows[1]] : 0;
        int64_t outerStride = rows.size() >= 3 ? xs[rows[2]] : 0;
        int64_t tile = width ? (8192 / width) * width : 8192;
        int64_t segments = (period - 1) / tile + 1;
        uint32_t blocks = std::min<int64_t>(56, segments * (total / period));
        enqueue("masked_stream", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(masked_stream)(blocks, stream, x.data_ptr(), mask.data_ptr(),
                    output.data_ptr(), total, period, fill, width, innerRows, middleRows,
                    innerStride, middleStride, outerStride);
        });
        return output;
    }

    std::vector<int64_t> meta;
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
        if (shape[axis] == 1) continue;
        if (!meta.empty()) {
            auto pos = meta.size() - 3;
            if (xs[axis] == meta[pos] * meta[pos + 1] && ms[axis] == meta[pos] * meta[pos + 2]) {
                meta[pos] *= shape[axis];
                continue;
            }
        }
        meta.insert(meta.end(), {shape[axis], xs[axis], ms[axis]});
    }
    uint32_t dims = meta.size() / 3;
    at::Tensor metadata;
    if (dims > 2) metadata = at::tensor(at::ArrayRef<int64_t>(meta), x.options().dtype(at::kLong));
    if (meta.empty()) meta.push_back(1);
    meta.resize(6, 0);
    uint32_t blocks = std::min<int64_t>(56, (total - 1) / 256 + 1);
    uint32_t bytes = x.element_size();
    enqueue("masked_strided", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(masked_strided)(blocks, stream, x.data_ptr(), mask.data_ptr(),
                output.data_ptr(), metadata.defined() ? metadata.data_ptr() : nullptr, total,
                bits[0], bits[1], bytes, dims, meta[0], meta[1], meta[2], meta[4], meta[5]);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("mask"), pybind11::arg("value"));
}
