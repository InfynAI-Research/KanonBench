import torch_npu
import kanon_op

CUSTOM_KERNELS = {'aten.topk.default': kanon_op.run}
