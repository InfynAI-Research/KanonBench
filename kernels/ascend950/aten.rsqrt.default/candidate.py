import torch_npu
import kanon_op
_module = kanon_op
candidate = _module.candidate
CUSTOM_KERNELS = {'aten.rsqrt.default': candidate}
