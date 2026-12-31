#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>

extern "C" void launch_prepare(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, unsigned, unsigned);
static inline bool parse_ptr(PyObject* obj, void** out) {
    if (obj == Py_None) { *out = nullptr; return true; }
    auto v = PyLong_AsUnsignedLongLong(obj);
    if (PyErr_Occurred()) return false;
    *out = reinterpret_cast<void*>(static_cast<uintptr_t>(v));
    return true;
}
static PyObject* prepare(PyObject*, PyObject* args) {
    PyObject* obj[6];
    void* ptr[6];
    unsigned count, descending;
    if (!PyArg_ParseTuple(args, "OOOOOOII", &obj[0], &obj[1], &obj[2], &obj[3], &obj[4], &obj[5], &count, &descending)) return nullptr;
    for (int i = 0; i < 6; ++i) if (!parse_ptr(obj[i], &ptr[i])) return nullptr;
    launch_prepare(ptr[0], static_cast<uint8_t*>(ptr[1]), static_cast<uint8_t*>(ptr[2]), static_cast<uint8_t*>(ptr[3]), static_cast<uint8_t*>(ptr[4]), static_cast<uint8_t*>(ptr[5]), count, descending);
    Py_RETURN_NONE;
}
static PyMethodDef _kanon_shim_methods[] = {
    {"launch_prepare", prepare, METH_VARARGS, nullptr}, {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef _kanon_shim_module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, _kanon_shim_methods};
PyMODINIT_FUNC PyInit_kanon_op(void) { return PyModule_Create(&_kanon_shim_module); }
