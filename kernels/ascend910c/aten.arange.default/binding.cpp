#include <Python.h>
#include <ATen/ops/empty_strided.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/Layout.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

extern "C" void launch_indices(void*, uint8_t*, uint32_t, bool);

static PyObject* dispatch(PyObject*, PyObject* const* args, Py_ssize_t count) {
    if (count != 2 || !THPVariable_Check(args[0]) || !PyBool_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError, "expected output tensor and specialization flag");
        return nullptr;
    }
    try {
        const auto& output = THPVariable_Unpack(args[0]);
        TORCH_CHECK(output.device().type() == c10::DeviceType::PrivateUse1 &&
                    output.scalar_type() == at::kLong && output.is_contiguous() &&
                    output.dim() == 1 && output.numel() > 0 && output.numel() <= 16777216,
                    "invalid indices output");
        auto stream = c10_npu::getCurrentNPUStream(output.get_device()).stream();
        launch_indices(stream, reinterpret_cast<uint8_t*>(output.data_ptr<int64_t>()),
                       static_cast<uint32_t>(output.numel()), args[1] == Py_True);
        Py_RETURN_NONE;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

static PyObject* make_output(long length, long index, bool specialize) {
    try {
        TORCH_CHECK(length >= 0 && length <= 16777216 && index >= -1 && index <= 127, "invalid indices allocation");
        c10::Device device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(index));
        c10::DeviceGuard guard(device);
        auto output = at::empty_strided({length}, {1}, at::TensorOptions().device(device).dtype(at::kLong));
        if (length) {
            auto stream = c10_npu::getCurrentNPUStream(output.get_device()).stream();
            launch_indices(stream, reinterpret_cast<uint8_t*>(output.data_ptr<int64_t>()),
                           static_cast<uint32_t>(length), specialize);
        }
        return THPVariable_Wrap(output);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

static PyObject* allocate_launch(PyObject*, PyObject* const* args, Py_ssize_t count) {
    if (count != 3 || !PyLong_Check(args[0]) || !PyLong_Check(args[1]) || !PyBool_Check(args[2])) {
        PyErr_SetString(PyExc_TypeError, "expected length, device index and specialization flag");
        return nullptr;
    }
    const long length = PyLong_AsLong(args[0]);
    const long index = PyLong_AsLong(args[1]);
    if (PyErr_Occurred()) return nullptr;
    return make_output(length, index, args[2] == Py_True);
}

static PyObject* candidate(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* names) {
    static const char* fields[] = {"end", "dtype", "layout", "device", "pin_memory"};
    PyObject* values[5] = {};
    if (count > 1) {
        PyErr_SetString(PyExc_TypeError, "expected one positional argument");
        return nullptr;
    }
    if (count) values[0] = args[0];
    const auto keywords = names ? PyTuple_GET_SIZE(names) : 0;
    for (Py_ssize_t pos = 0; pos < keywords; ++pos) {
        auto key = PyTuple_GET_ITEM(names, pos);
        int slot = 0;
        while (slot < 5 && PyUnicode_CompareWithASCIIString(key, fields[slot]) != 0) ++slot;
        if (slot == 5 || values[slot]) {
            PyErr_Format(PyExc_TypeError, "unexpected or duplicate keyword: %U", key);
            return nullptr;
        }
        values[slot] = args[count + pos];
    }
    auto [end, dtype, layout, device, pin] = values;
    if (!end) {
        PyErr_SetString(PyExc_TypeError, "missing required argument: end");
        return nullptr;
    }
    int pinned = pin && pin != Py_False ? PyObject_IsTrue(pin) : 0;
    if (pinned < 0) return nullptr;
    if (pinned || (dtype && dtype != Py_None && (!THPDtype_Check(dtype) || reinterpret_cast<THPDtype*>(dtype)->scalar_type != at::kLong)) ||
        (layout && layout != Py_None && (!THPLayout_Check(layout) || reinterpret_cast<THPLayout*>(layout)->layout != at::kStrided))) {
        PyErr_SetString(PyExc_ValueError, "expected strided unpinned int64 output");
        return nullptr;
    }
    int overflow = 0;
    long length = PyLong_Check(end) ? PyLong_AsLongAndOverflow(end, &overflow) : -1;
    if (overflow || length < 0 || length > 16777216) {
        PyErr_SetString(PyExc_ValueError, "unsupported integer end");
        return nullptr;
    }
    long index = 0;
    int select_device = device && device != Py_None ? PyObject_IsTrue(device) : 0;
    if (select_device < 0) return nullptr;
    if (select_device) {
        PyObject* selected = THPDevice_Check(device) ? Py_NewRef(device) :
            PyObject_CallOneArg(reinterpret_cast<PyObject*>(&THPDeviceType), device);
        if (!selected) return nullptr;
        auto parsed = reinterpret_cast<THPDevice*>(selected)->device;
        Py_DECREF(selected);
        if (parsed.type() != c10::DeviceType::PrivateUse1) {
            PyErr_SetString(PyExc_ValueError, "expected NPU device");
            return nullptr;
        }
        index = parsed.index();
    }
    return make_output(length, index, true);
}

static PyMethodDef methods[] = {
    {"candidate", reinterpret_cast<PyCFunction>(candidate), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"allocate_launch", reinterpret_cast<PyCFunction>(allocate_launch), METH_FASTCALL, nullptr},
    {"dispatch", reinterpret_cast<PyCFunction>(dispatch), METH_FASTCALL, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
