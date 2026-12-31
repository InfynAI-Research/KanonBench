#include <Python.h>
#include <ATen/ops/empty_strided.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <algorithm>

extern "C" void launch_square(void *, uint8_t *, uint8_t *, uint32_t, uint32_t);

static PyObject *square(PyObject *, PyObject *argument) {
    HANDLE_TH_ERRORS
    TORCH_CHECK_TYPE(THPVariable_Check(argument), "expected a tensor");
    const auto &source = THPVariable_Unpack(argument);
    const auto count = source.numel();
    TORCH_CHECK_VALUE(source.device().type() == c10::DeviceType::PrivateUse1 && source.scalar_type() == at::kBFloat16 &&
                      source.is_contiguous() && count > 0 && count % 1856 == 0,
                      "expected a contiguous NPU BF16 tensor of whole tiles");
    const auto tiles = static_cast<uint32_t>(count / 1856);
    const c10::DeviceGuard guard(source.device());
    auto output = at::empty_strided(source.sizes(), source.strides(), source.options());
    auto stream = c10_npu::getCurrentNPUStream(source.get_device()).stream();
    launch_square(stream, static_cast<uint8_t *>(source.data_ptr()),
                  static_cast<uint8_t *>(output.data_ptr()), tiles, std::min(tiles, 40u));
    return THPVariable_Wrap(output);
    END_HANDLE_TH_ERRORS
}

static PyMethodDef methods[] = {{"square", square, METH_O, nullptr}, {nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
