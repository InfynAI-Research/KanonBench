import torch_npu
import kanon_op

CUSTOM_KERNELS = {"aten.relu.default": kanon_op.candidate}
