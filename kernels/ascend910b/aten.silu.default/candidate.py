import torch_npu
import kanon_op

CUSTOM_KERNELS = {'aten.silu.default': kanon_op.candidate}
