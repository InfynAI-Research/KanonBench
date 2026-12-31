import torch_npu
import kanon_op

CUSTOM_KERNELS = {'aten.sum.dim_IntList': kanon_op.launch}
