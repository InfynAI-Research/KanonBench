import torch
import torch_npu
import kanon_op


CUSTOM_KERNELS = {'aten.div.Tensor': kanon_op.divide}
