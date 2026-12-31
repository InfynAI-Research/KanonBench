#include <torch/csrc/autograd/python_variable.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

extern "C" void launch_div_rows(void*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);

template<uint32_t specialize>
static PyObject* dispatch(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (__builtin_expect(nargs != 2 || !THPVariable_Check(args[0]) || !THPVariable_Check(args[1]), 0)) {
        PyErr_SetString(PyExc_TypeError, "expected two tensors");
        return nullptr;
    }
    try {
        const auto& values = THPVariable_Unpack(args[0]);
        const auto& divisors = THPVariable_Unpack(args[1]);
        if (__builtin_expect(values.dim() != 2 || divisors.dim() != 2 ||
            values.device().type() != c10::DeviceType::PrivateUse1 || divisors.device() != values.device() ||
            values.scalar_type() != at::kFloat || divisors.scalar_type() != at::kFloat ||
            !values.is_contiguous() || !divisors.is_contiguous(), 0)) {
            PyErr_SetString(PyExc_ValueError, "expected contiguous NPU FP32 rows and column divisors");
            return nullptr;
        }
        const auto valueShape = values.sizes();
        const auto divisorShape = divisors.sizes();
        const auto rows = valueShape[0];
        const auto width = valueShape[1];
        if (__builtin_expect(divisorShape[0] != rows || divisorShape[1] != 1 ||
            rows > UINT32_MAX || width > UINT32_MAX || divisors.is_neg(), 0)) {
            PyErr_SetString(PyExc_ValueError, "expected contiguous NPU FP32 rows and column divisors");
            return nullptr;
        }
        if (rows == 0 || width == 0) return Py_NewRef(args[0]);
        const auto a = reinterpret_cast<uintptr_t>(values.data_ptr());
        const auto b = reinterpret_cast<uintptr_t>(divisors.data_ptr());
        if (!(a == b && width == 1) &&
            (a < b ? b - a < values.nbytes() : a - b < divisors.nbytes())) {
            PyErr_SetString(PyExc_ValueError, "overlapping divisor and destination");
            return nullptr;
        }
        auto stream = c10_npu::getCurrentNPUStream(values.get_device()).stream();
        launch_div_rows(stream, static_cast<uint8_t*>(values.data_ptr()),
                        static_cast<uint8_t*>(divisors.data_ptr()), rows, width, specialize);
        return Py_NewRef(args[0]);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

static PyMethodDef methods[] = {
    {"candidate", reinterpret_cast<PyCFunction>(dispatch<1>), METH_FASTCALL, nullptr},
    {"generic", reinterpret_cast<PyCFunction>(dispatch<0>), METH_FASTCALL, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
