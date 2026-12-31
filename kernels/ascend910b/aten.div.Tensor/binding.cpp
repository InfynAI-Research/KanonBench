#include <Python.h>
#include <algorithm>
#include <cmath>
#include <acl/acl_rt.h>
#include <ATen/ops/empty_like.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" uint32_t aclrtlaunch_divide_tiles(uint32_t, void*, void*, void*, void*, uint32_t, uint32_t, float);

static PyObject* divide(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    HANDLE_TH_ERRORS
    TORCH_CHECK(nargs == 2 && THPVariable_Check(args[0]), "expected two division operands");
    const at::Tensor input = THPVariable_Unpack(args[0]);
    const auto count = input.numel();
    TORCH_CHECK_VALUE(input.device().type() == c10::DeviceType::PrivateUse1 && input.is_contiguous(), "expected contiguous NPU input");
    const bool bf16 = input.scalar_type() == at::kBFloat16;
    TORCH_CHECK_VALUE((bf16 || input.scalar_type() == at::kFloat) && count % (bf16 ? 16 : 8) == 0 && count <= UINT32_MAX, "unsupported division input");
    at::Tensor rhs;
    float scalar = 1.0f;
    uint32_t mode = bf16 ? 1 : 0;
    uint32_t blocks = bf16 ? std::min<int64_t>(32, (count + 2047) / 2048) : 4;
    if (THPVariable_Check(args[1])) {
        rhs = THPVariable_Unpack(args[1]);
        TORCH_CHECK_VALUE(!bf16 && rhs.device() == input.device() && rhs.scalar_type() == at::kLong && rhs.sizes() == input.sizes() && rhs.is_contiguous(), "unsupported tensor division");
        mode = 2;
        blocks = std::min<int64_t>(32, (count + 511) / 512);
    } else {
        scalar = static_cast<float>(PyFloat_AsDouble(args[1]));
        if (PyErr_Occurred()) return nullptr;
        if (!bf16 && count % 64 == 0 && count <= 8 * 6144 && std::isnormal(scalar) && std::isnormal(1.0f / scalar)) {
            mode = 3;
            blocks = count <= 4 * 6144 ? 4 : 8;
            scalar = 1.0f / scalar;
        }
    }
    c10::DeviceGuard guard(input.device());
    auto output = at::empty_like(input);
    if (count) {
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        if (c10_npu::check_enqueue_need_use(stream)) {
            const aclError status = aclrtUseStreamResInCurrentThread(stream);
            TORCH_CHECK(status == ACL_SUCCESS, "enqueue stream binding failed: ", status);
        }
        at_npu::native::OpCommand::RunOpApiV2("divide_tiles", [input, rhs, output, stream, blocks, count, mode, scalar]() -> aclError {
            if (c10_npu::check_dequeue_need_use(stream)) {
                const aclError status = aclrtUseStreamResInCurrentThread(stream);
                if (status != ACL_SUCCESS) return status;
            }
            const aclError status = static_cast<aclError>(aclrtlaunch_divide_tiles(blocks, stream, input.data_ptr(), rhs.defined() ? rhs.data_ptr() : nullptr, output.data_ptr(), static_cast<uint32_t>(count), mode, scalar));
            if (status != ACL_SUCCESS) return status;
            return ACL_SUCCESS;
        });
    }
    return THPVariable_Wrap(output);
    END_HANDLE_TH_ERRORS
}

static PyMethodDef methods[] = {
    {"divide", reinterpret_cast<PyCFunction>(divide), METH_FASTCALL, nullptr},
    {nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC _kanon_orig_init() { return PyModule_Create(&module); }
