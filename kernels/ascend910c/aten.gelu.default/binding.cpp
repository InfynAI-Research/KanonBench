#include <Python.h>
#include <ATen/ops/empty.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <algorithm>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <cstdint>

#define KANON_TUNE_TILE_ELEMENTS 1024

extern "C" void launch_pitched_gelu(uint8_t*, uint8_t*, void*, uint32_t, uint32_t, uint32_t, uint32_t);

static PyObject* launch(PyObject*, PyObject* arg) {
    try {
        TORCH_CHECK(THPVariable_Check(arg), "expected a tensor");
        const auto& input = THPVariable_Unpack(arg);
        TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 && input.scalar_type() == at::kBFloat16, "expected NPU BF16");
        const int64_t total = input.numel();
        int64_t span, pitch;
        if (!input.is_contiguous() && input.dim() == 2 && input.stride(1) == 1 &&
            input.size(1) > 0 && input.size(1) <= 4096 && input.size(1) % 16 == 0 &&
            input.stride(0) >= input.size(1)) {
            span = input.size(1);
            pitch = input.stride(0);
        } else {
            TORCH_CHECK(input.is_contiguous(), "unsupported layout");
            constexpr int64_t minSpan = 1536;
            constexpr int64_t maxSpan = 4096;
            if (total % 64 == 0 && total && total <= 48 * maxSpan) {
                // Use a full vector mask on every tile when a uniform partition exists.
                int64_t parts = std::min<int64_t>(14, (total + 511) / 512);
                while (parts > 1 && (total / 64) % parts != 0) --parts;
                span = std::min<int64_t>(maxSpan,total / parts);
            } else if (total <= maxSpan) {
                constexpr int64_t tinySpan = KANON_TUNE_TILE_ELEMENTS;
                static_assert(tinySpan >= 1024 && tinySpan <= 2048 && tinySpan % 64 == 0);
                span = tinySpan;
            } else if (total <= 48 * minSpan) {
                span = maxSpan;
            } else {
                span = std::clamp<int64_t>(((total + 3071) / 3072) * 64, minSpan, maxSpan);
            }
            pitch = span;
        }
        const int64_t tiles = (total + span - 1) / span;
        TORCH_CHECK(total <= UINT32_MAX && pitch <= UINT32_MAX && tiles * span <= UINT32_MAX && (tiles < 2 || pitch <= UINT32_MAX / (tiles - 1)), "layout exceeds launch indexing");
        const c10::DeviceGuard guard(input.device());
        auto output = at::empty(input.sizes(), input.options());
        if (total) {
            auto stream = c10_npu::getCurrentNPUStream(input.get_device()).stream(false);
            if (c10_npu::check_enqueue_need_use(stream))
                TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
            at_npu::native::OpCommand::RunOpApiV2("PitchedGelu", [input,output,stream,total,span,pitch,tiles]() -> aclError {
                if (c10_npu::check_dequeue_need_use(stream))
                    if (auto status = aclrtUseStreamResInCurrentThread(stream)) return status;
                launch_pitched_gelu(static_cast<uint8_t*>(input.data_ptr()), static_cast<uint8_t*>(output.data_ptr()), stream, total, span, pitch, std::min<int64_t>(48, tiles));
                return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            });
        }
        return THPVariable_Wrap(output);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

static PyObject* dispatch(PyObject* module, PyObject* const* args, Py_ssize_t positional, PyObject* keywords) {
    if (positional == 2 && !keywords && PyUnicode_Check(args[1]) &&
        PyUnicode_CompareWithASCIIString(args[1], "tanh") == 0)
        return launch(module,args[0]);
    if (positional > 1) {
        PyErr_SetString(PyExc_TypeError, "approximate is keyword-only");
        return nullptr;
    }
    PyObject* input = positional ? args[0] : nullptr;
    PyObject* approximate = nullptr;
    const Py_ssize_t count = keywords ? PyTuple_GET_SIZE(keywords) : 0;
    for (Py_ssize_t index = 0; index < count; ++index) {
        PyObject* key = PyTuple_GET_ITEM(keywords, index);
        if (!approximate && PyUnicode_CompareWithASCIIString(key, "approximate") == 0) {
            approximate = args[positional + index];
        } else if (!input && PyUnicode_CompareWithASCIIString(key, "self") == 0) {
            input = args[positional + index];
        } else {
            PyErr_SetString(PyExc_TypeError, "unexpected or duplicate keyword argument");
            return nullptr;
        }
    }
    if (!input) {
        PyErr_SetString(PyExc_TypeError, "missing self");
        return nullptr;
    }
    if (!approximate || !PyUnicode_Check(approximate) || PyUnicode_CompareWithASCIIString(approximate, "tanh") != 0) {
        PyErr_SetString(PyExc_ValueError, "expected tanh-GELU");
        return nullptr;
    }
    return launch(module, input);
}

static PyMethodDef methods[] = {{"launch", reinterpret_cast<PyCFunction>(dispatch), METH_FASTCALL | METH_KEYWORDS, nullptr}, {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
