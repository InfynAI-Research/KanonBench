#include <Python.h>
#include <ATen/ops/empty_like.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

extern "C" void launch_div(void*, uint8_t*, uint8_t*, uint8_t*, uint32_t, float, uint32_t, uint32_t);

static PyObject* scalar_div(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    HANDLE_TH_ERRORS
    if (nargs != 2 || !THPVariable_Check(args[0])) {
        PyErr_SetString(PyExc_TypeError, "expected a tensor and a divisor");
        return nullptr;
    }
    const auto& input = THPVariable_Unpack(args[0]);
    if (!input.device().is_privateuseone() || !input.is_contiguous() || input.scalar_type() != at::kFloat || input.numel() % 8 || input.numel() > UINT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "expected aligned contiguous NPU float32 input");
        return nullptr;
    }
    double scalar = PyFloat_AsDouble(args[1]);
    if (PyErr_Occurred()) return nullptr;
    auto output = at::empty_like(input);
    auto stream = c10_npu::getCurrentNPUStream(input.get_device()).stream();
    launch_div(stream, static_cast<uint8_t*>(input.data_ptr()), nullptr, static_cast<uint8_t*>(output.data_ptr()), input.numel(), scalar, 0, 1);
    return THPVariable_Wrap(output);
    END_HANDLE_TH_ERRORS
}

static PyObject* dispatch(PyObject* routes, PyObject* const* args, Py_ssize_t nargs, PyObject* keywords) {
    if (keywords || nargs != 2 || !THPVariable_CheckExact(args[0])) {
        return PyObject_Vectorcall(PyTuple_GET_ITEM(routes, 1), args, nargs, keywords);
    }
    if (THPVariable_Unpack(args[0]).scalar_type() == at::kFloat && !THPVariable_Check(args[1])) {
        return scalar_div(nullptr, args, nargs);
    }
    PyObject* run_args[] = {args[0], args[1], PyTuple_GET_ITEM(routes, 2)};
    return PyObject_Vectorcall(PyTuple_GET_ITEM(routes, 0), run_args, 3, nullptr);
}

static PyMethodDef entry = {"candidate", reinterpret_cast<PyCFunction>(dispatch), METH_FASTCALL | METH_KEYWORDS, nullptr};

static PyObject* make_entry(PyObject*, PyObject* routes) {
    if (PyTuple_GET_SIZE(routes) != 3 || !PyCallable_Check(PyTuple_GET_ITEM(routes, 0)) || !PyCallable_Check(PyTuple_GET_ITEM(routes, 1))) {
        PyErr_SetString(PyExc_TypeError, "expected run, keyword handler and block count");
        return nullptr;
    }
    return PyCFunction_New(&entry, routes);
}

static PyMethodDef methods[] = {
    {"scalar_div", reinterpret_cast<PyCFunction>(scalar_div), METH_FASTCALL, nullptr},
    {"make_entry", make_entry, METH_VARARGS, nullptr},
    {nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC _kanon_orig_init() { return PyModule_Create(&module); }
