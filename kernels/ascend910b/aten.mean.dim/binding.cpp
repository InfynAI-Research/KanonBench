#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#include <ATen/ops/empty.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <limits>

extern "C" void launch_mean(void*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);

static PyObject* run(PyObject*, PyObject* argument) {
    try {
        if (!THPVariable_Check(argument)) {
            return PyErr_Format(PyExc_TypeError, "Expected a tensor");
        }
        const auto& input = THPVariable_Unpack(argument);
        if (input.device().type() != c10::DeviceType::PrivateUse1 ||
            input.scalar_type() != at::kFloat || !input.is_contiguous() || input.dim() == 0) {
            return PyErr_Format(PyExc_ValueError, "Expected contiguous FP32 NPU input");
        }
        const auto width = input.size(-1);
        if (width <= 0 || width > 5376 || width % 64) {
            return PyErr_Format(PyExc_ValueError, "Unsupported reduction width");
        }
        const auto rows = input.numel() / width;
        if (rows > std::numeric_limits<uint32_t>::max() / width) {
            return PyErr_Format(PyExc_ValueError, "Input exceeds kernel index range");
        }
        c10::DeviceGuard guard(input.device());
        c10::SmallVector<int64_t, 5> shape(input.sizes().begin(), input.sizes().end());
        shape.back() = 1;
        auto output = at::empty(shape, input.options());
        if (rows) {
            auto stream = c10_npu::getCurrentNPUStream(input.get_device()).stream();
            launch_mean(stream, static_cast<uint8_t*>(input.data_ptr()),
                        static_cast<uint8_t*>(output.data_ptr()), rows, width, input.is_neg() ? 2u : 0u);
        }
        return THPVariable_Wrap(output);
    } catch (const std::exception& error) {
        return PyErr_Format(PyExc_RuntimeError, "%s", error.what());
    }
}

static PyObject* mean(PyObject* module, PyObject* const* args, Py_ssize_t nargs, PyObject* keywords) {
    if (nargs > 3) return PyErr_Format(PyExc_TypeError, "dtype is keyword-only");
    PyObject* values[4] = {};
    for (Py_ssize_t index = 0; index < nargs; ++index) values[index] = args[index];
    const char* names[] = {"self", "dim", "keepdim", "dtype"};
    for (Py_ssize_t index = 0; keywords && index < PyTuple_GET_SIZE(keywords); ++index) {
        auto key = PyTuple_GET_ITEM(keywords, index);
        unsigned slot = 0;
        while (slot < 4 && PyUnicode_CompareWithASCIIString(key, names[slot]) != 0) ++slot;
        if (slot == 4 || values[slot]) return PyErr_Format(PyExc_TypeError, "Unexpected or duplicate argument: %U", key);
        values[slot] = args[nargs + index];
    }
    if (!values[0] || !values[1]) return PyErr_Format(PyExc_TypeError, "self and dim are required");
    auto dim = values[1];
    auto axis = dim;
    if (PyList_CheckExact(dim) && PyList_GET_SIZE(dim) == 1) axis = PyList_GET_ITEM(dim, 0);
    if (PyTuple_CheckExact(dim) && PyTuple_GET_SIZE(dim) == 1) axis = PyTuple_GET_ITEM(dim, 0);
    auto dict = PyModule_GetDict(module);
    int overflow = 0;
    int valid = PyLong_CheckExact(axis) && PyLong_AsLongAndOverflow(axis, &overflow) == -1 && !overflow;
    if (!valid) {
        auto dims = PyDict_GetItemString(dict, "accepted_dims");
        if (!dims) return PyErr_Format(PyExc_RuntimeError, "Missing axis configuration");
        valid = PySequence_Contains(dims, dim);
    }
    if (valid > 0) valid = values[2] ? PyObject_IsTrue(values[2]) : 0;
    if (valid > 0 && values[3] && values[3] != Py_None) {
        auto dtypes = PyDict_GetItemString(dict, "accepted_dtypes");
        if (!dtypes) return PyErr_Format(PyExc_RuntimeError, "Missing dtype configuration");
        valid = PySequence_Contains(dtypes, values[3]);
    }
    if (valid < 0) return nullptr;
    if (!valid) return PyErr_Format(PyExc_ValueError, "Expected FP32 last-axis keepdim reduction");
    return run(module, values[0]);
}

static PyMethodDef methods[] = {{"run", run, METH_O, nullptr},
    {"mean", reinterpret_cast<PyCFunction>(mean), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
