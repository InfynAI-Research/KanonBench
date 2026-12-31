import torch_npu
import kanon_op

CUSTOM_KERNELS = {'aten.pow.Tensor_Scalar': kanon_op.power}
