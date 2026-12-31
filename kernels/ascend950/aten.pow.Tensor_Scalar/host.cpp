#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/DefaultDtype.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_pow_square_small.h"
#include "aclrtlaunch_pow_square_aligned.h"
#include "aclrtlaunch_pow_rsqrt_small.h"
#include "aclrtlaunch_pow_square_stream.h"
#include "aclrtlaunch_pow_generic.h"
#include "aclrtlaunch_square_word.h"
#include "aclrtlaunch_inverse_word.h"

namespace {
constexpr int64_t Tile = 8192;

template <typename Launch>
void enqueue(const char *name, Launch launch) {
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

at::ScalarType promoted(at::ScalarType type, const at::Scalar &exponent) {
    if (at::isComplexType(type)) return type;
    if (exponent.isComplex()) {
        if (at::isFloatingType(type)) {
            return type == at::kBFloat16 ? at::kComplexFloat : c10::toComplexType(type);
        }
        return c10::typeMetaToScalarType(c10::get_default_complex_dtype());
    }
    if (at::isFloatingType(type)) return type;
    if (exponent.isFloatingPoint()) return c10::get_default_dtype_as_scalartype();
    if (exponent.isIntegral(false)) {
        TORCH_CHECK(exponent.toLong() >= 0, "Integers to negative integer powers are not allowed.");
        if (type == at::kBool) return at::kLong;
    }
    TORCH_CHECK(type != at::kBool, "pow is not implemented for two boolean operands");
    return type;
}

std::vector<int64_t> descriptor(const at::Tensor &input, const at::Tensor &output) {
    std::vector<int64_t> meta;
    for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
        const auto size = input.size(axis);
        if (size == 1) continue;
        const auto src = input.stride(axis);
        const auto dst = output.stride(axis);
        if (!meta.empty()) {
            auto *inner = meta.data() + meta.size() - 3;
            if (src == inner[0] * inner[1] && dst == inner[0] * inner[2]) {
                inner[0] *= size;
                continue;
            }
        }
        meta.insert(meta.end(), {size, src, dst});
    }
    return meta;
}

at::Scalar parseExponent(pybind11::handle value) {
    if (PyBool_Check(value.ptr())) return at::Scalar(value.ptr() == Py_True);
    if (PyLong_Check(value.ptr())) return at::Scalar(value.cast<int64_t>());
    if (PyFloat_Check(value.ptr())) return at::Scalar(value.cast<double>());
    if (PyComplex_Check(value.ptr())) {
        const auto number = PyComplex_AsCComplex(value.ptr());
        if (PyErr_Occurred()) throw pybind11::error_already_set();
        return at::Scalar(c10::complex<double>(number.real, number.imag));
    }
    throw pybind11::type_error("Expected a numeric scalar exponent");
}

at::Tensor run(at::Tensor input, pybind11::object scalarArg) {
    const auto exponent = parseExponent(scalarArg);
    c10::DeviceGuard guard(input.device());
    const int64_t count = input.numel();
    const auto type = input.scalar_type();
    if (type == at::kFloat && count > 0 && input.is_contiguous() && !input.is_neg()) {
        const bool square = (exponent.isIntegral(false) && exponent.toLong() == 2) ||
                            (exponent.isFloatingPoint() && exponent.toDouble() == 2.0);
        const bool inverseRoot = count <= Tile && exponent.isFloatingPoint() && exponent.toDouble() == -0.5;
        if (square || inverseRoot) {
            auto output = at::empty_like(input);
            if (count == 1) {
                if (square) {
                    enqueue("square_word", [=](aclrtStream stream) {
                        return ACLRT_LAUNCH_KERNEL(square_word)(1, stream, input.data_ptr(), output.data_ptr());
                    });
                } else {
                    enqueue("inverse_word", [=](aclrtStream stream) {
                        return ACLRT_LAUNCH_KERNEL(inverse_word)(1, stream, input.data_ptr(), output.data_ptr());
                    });
                }
            } else if (count > Tile) {
                const uint32_t cores = std::min<int64_t>(56, (count - 1) / Tile + 1);
                enqueue("pow_square_stream", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(pow_square_stream)(cores, stream, input.data_ptr(), output.data_ptr(), count);
                });
            } else if (square) {
                if (count % (256 / sizeof(float)) == 0 &&
                    (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31) == 0 &&
                    (reinterpret_cast<uintptr_t>(output.data_ptr()) & 31) == 0) {
                    enqueue("pow_square_aligned", [=](aclrtStream stream) {
                        return ACLRT_LAUNCH_KERNEL(pow_square_aligned)(1, stream, input.data_ptr(),
                            output.data_ptr(), static_cast<uint32_t>(count * sizeof(float)));
                    });
                } else {
                    enqueue("pow_square_small", [=](aclrtStream stream) {
                        return ACLRT_LAUNCH_KERNEL(pow_square_small)(1, stream, input.data_ptr(), output.data_ptr(), static_cast<uint32_t>(count));
                    });
                }
            } else {
                enqueue("pow_rsqrt_small", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(pow_rsqrt_small)(1, stream, input.data_ptr(), output.data_ptr(), static_cast<uint32_t>(count));
                });
            }
            return output;
        }
    }
    const auto resultType = promoted(type, exponent);
    auto output = at::empty_like(input, input.options().dtype(resultType));
    if (count == 0) return output;
    TORCH_CHECK(resultType != at::kDouble && resultType != at::kComplexDouble,
                "Native FP64 arithmetic unavailable on this AIV target");
    auto meta = descriptor(input, output);
    const int64_t rank = meta.size() / 3;
    at::Tensor extra;
    if (rank > 2) {
        extra = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    }
    meta.resize(6, 0);
    const bool integral = exponent.isIntegral(true);
    const int64_t power = integral ? exponent.toLong() : 0;
    const auto scalar = exponent.toComplexDouble();
    const float real = static_cast<float>(scalar.real());
    const float imag = static_cast<float>(scalar.imag());
    const uint32_t flags = static_cast<uint32_t>(integral) | (input.is_neg() ? 2U : 0U) |
                           (input.is_conj() ? 4U : 0U) | (exponent.isComplex() ? 8U : 0U);
    const uint32_t cores = std::min<int64_t>(56, (count - 1) / 256 + 1);
    enqueue("pow_generic", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(pow_generic)(cores, stream, input.data_ptr(), output.data_ptr(),
            extra.defined() ? extra.data_ptr() : input.data_ptr(), count, rank,
            meta[0], meta[1], meta[2], meta[3], meta[4], meta[5],
            static_cast<uint32_t>(type), static_cast<uint32_t>(resultType), flags, power, real, imag);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("exponent"));
}
