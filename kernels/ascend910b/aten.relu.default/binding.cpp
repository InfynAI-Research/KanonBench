#include <Python.h>
#include <cstdint>
#include <utility>
#include <ATen/ops/empty_like.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>
#include "aclrtlaunch_rectify_tile.h"
#include "aclrtlaunch_rectify_stream.h"
#include "rectify_config.h"

static PyObject* candidate(PyObject*, PyObject* argument) {
    HANDLE_TH_ERRORS
    TORCH_CHECK(THPVariable_Check(argument), "expected a tensor");
    const auto& input = THPVariable_Unpack(argument);
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                input.scalar_type() == at::kBFloat16 && input.is_contiguous(),
                "expected contiguous BF16 NPU input");
    const auto count = input.numel();
    TORCH_CHECK(count <= UINT32_MAX, "element count exceeds the 32-bit kernel interface");
    c10::DeviceGuard guard(input.device());
    auto output = at::empty_like(input);
    if (count) {
        constexpr uint32_t maxCores = 40;
        const uint32_t n = static_cast<uint32_t>(count);
        const uint32_t tiles = 1u + (n - 1u) / kShortWords;
        const uint32_t chunks = 1u + (n - 1u) / kStreamWords;
        const uint32_t blocks = chunks < maxCores ? chunks : maxCores;
        auto stream = c10_npu::getCurrentNPUStream(input.get_device()).stream(false);
        if (c10_npu::check_enqueue_need_use(stream)) {
            TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
        }
        at_npu::native::OpCommand::RunOpApiV2("Bf16Rectify", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            }
            if (tiles <= maxCores)
                return ACLRT_LAUNCH_KERNEL(rectify_tile)(tiles, stream, input.data_ptr(),
                                                        output.data_ptr(), n);
            return ACLRT_LAUNCH_KERNEL(rectify_stream)(blocks, stream, input.data_ptr(),
                                                      output.data_ptr(), n);
        });
    }
    return THPVariable_Wrap(std::move(output));
    END_HANDLE_TH_ERRORS
}

static PyMethodDef methods[] = {
    {"candidate", candidate, METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
