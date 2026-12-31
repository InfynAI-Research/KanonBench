#include <Python.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <algorithm>

#include <vector>
using Launch = uint32_t(uint32_t, void*, void*, void*, uint64_t, uint32_t, uint32_t, uint32_t);
extern "C" Launch aclrtlaunch_silu_lanes, aclrtlaunch_silu_bf16, aclrtlaunch_silu_fp32;
extern "C" uint32_t aclrtlaunch_pack_view(uint32_t, void*, void*, void*, uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t);

static PyObject* run(PyObject*, PyObject* argument) {
    HANDLE_TH_ERRORS
    TORCH_CHECK(THPVariable_Check(argument), "expected tensor");
    const auto& source = THPVariable_Unpack(argument);
    const auto dtype = source.scalar_type();
    TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1 &&
                (dtype == at::kBFloat16 || dtype == at::kFloat), "expected BF16 or FP32 NPU tensor");
    const c10::DeviceGuard guard(source.device());
    const uint64_t size = source.numel();
    auto output = at::empty(source.sizes(), source.options());
    if (!size) return THPVariable_Wrap(std::move(output));
    constexpr uint32_t cores = 48;
    std::vector<int64_t> dims;
    for (int i = source.dim()-1; i >= 0; --i) {
        if (source.size(i) <= 1) continue;
        const int j = int(dims.size());
        if (j && dims[j-2] * dims[j-1] == source.stride(i)) {
            dims[j-2] *= source.size(i);
        } else {
            dims.push_back(source.size(i));
            dims.push_back(source.stride(i));
        }
    }
    const bool paired = !source.is_neg() && dtype == at::kBFloat16 && dims.size()==2 && dims[1]==2;
    // One 4 KiB input stripe per gather tile. Dense tiles fit all UB buffers.
    const uint64_t grain = (size - 1) / cores + 1;
    const uint32_t tile = paired ? 1024 : std::min<uint64_t>(8192, ((grain + 255) / 256) * 256);
    uint32_t width = 0, pitch = 0;
    bool pack = source.is_neg();
    if (!source.is_contiguous() && !paired && !pack) {
        if (dims.size()==4 && dims[1]==1 && dims[0] % tile==0 && dims[0]<=UINT32_MAX && dims[3]<=UINT32_MAX) {
            width = dims[0];
            pitch = dims[3];
        } else pack = true;
    }
    const uint32_t blocks = std::min<uint64_t>(cores, 1 + (size - 1) / tile);
    const uint32_t rank = dims.size()/2;
    const uint64_t inner = rank ? dims[0] : 1;
    const uint64_t slab = rank>1 ? inner*dims[2] : inner;
    const uint64_t unit = rank ? dims[1] : 0;
    const uint64_t pitchIn = rank>1 ? dims[3] : 0;
    Launch* launch = paired ? aclrtlaunch_silu_lanes :
        dtype == at::kFloat ? aclrtlaunch_silu_fp32 : aclrtlaunch_silu_bf16;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream)==ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2("KanonSilu", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        }
        void* input = source.data_ptr();
        if (pack) {
            const uint32_t bytes=source.element_size();
            for (uint64_t start=0; start<size; start+=slab) {
                uint64_t index=start/slab, offset=0;
                for (uint32_t axis=2; axis<rank; ++axis) {
                    offset += (index % dims[axis*2])*dims[axis*2+1];
                    index/=dims[axis*2];
                }
                auto x=static_cast<uint8_t*>(input)+offset*bytes;
                auto y=static_cast<uint8_t*>(output.data_ptr())+start*bytes;
                const auto err=aclrtlaunch_pack_view(blocks,stream,x,y,slab,inner,unit,pitchIn,bytes,source.is_neg());
                if (err) return err;
            }
            input = output.data_ptr();
        }
        return launch(blocks, stream, input, output.data_ptr(), size, tile, width, pitch);
    });
    return THPVariable_Wrap(std::move(output));
    END_HANDLE_TH_ERRORS
}

static PyObject* candidate(PyObject* module, PyObject* const* args, Py_ssize_t nargs, PyObject* names) {
    const Py_ssize_t keywords = names ? PyTuple_GET_SIZE(names) : 0;
    if (nargs == 1 && keywords == 0) {
        return run(module, args[0]);
    }
    if (nargs == 0 && keywords == 1 &&
        PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, 0), "self") == 0) {
        return run(module, args[0]);
    }
    PyErr_SetString(PyExc_TypeError, "candidate() requires exactly one argument: self");
    return nullptr;
}

static PyMethodDef methods[] = {
    {"candidate", reinterpret_cast<PyCFunction>(candidate), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
