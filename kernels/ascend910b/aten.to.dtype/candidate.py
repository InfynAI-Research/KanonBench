import torch_npu
import kanon_op

CUSTOM_KERNELS = {'aten.to.dtype': kanon_op.run}
