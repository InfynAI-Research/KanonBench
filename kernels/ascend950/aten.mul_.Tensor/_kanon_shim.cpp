#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>

extern "C" uint32_t aclrtlaunch_scale_inplace(uint32_t, void*, void*, void*, uint32_t);

// O& converter. The destination is a void* local in the wrapper.
static inline int parse_ptr(PyObject* obj, void* dest) {
    void*& out = *static_cast<void**>(dest);
    if (obj == Py_None) { out = nullptr; return 1; }
    auto value = PyLong_AsUnsignedLongLong(obj);
    if (PyErr_Occurred()) return 0;
    out = reinterpret_cast<void*>(static_cast<uintptr_t>(value));
    return 1;
}

static PyObject* scale(PyObject*, PyObject* args) {
    unsigned int blocks, count;
    void *stream, *data, *other;
    if (!PyArg_ParseTuple(args, "IO&O&O&I", &blocks, parse_ptr, &stream, parse_ptr, &data, parse_ptr, &other, &count)) return nullptr;
    uint32_t status;
    Py_BEGIN_ALLOW_THREADS
    status = aclrtlaunch_scale_inplace(blocks, stream, data, other, count);
    Py_END_ALLOW_THREADS
    return PyLong_FromUnsignedLong(status);
}

static PyMethodDef _kanon_shim_methods[] = {
    {"aclrtlaunch_scale_inplace", scale, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef _kanon_shim_module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, _kanon_shim_methods};
PyMODINIT_FUNC PyInit_kanon_op(void) { return PyModule_Create(&_kanon_shim_module); }
