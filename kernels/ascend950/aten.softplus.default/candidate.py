import torch_npu
import kanon_op

CUSTOM_KERNELS = {'aten.softplus.default': kanon_op.softplus}
