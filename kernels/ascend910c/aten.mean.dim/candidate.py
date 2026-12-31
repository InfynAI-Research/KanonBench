import torch_npu
import kanon_op


CUSTOM_KERNELS = {'aten.mean.dim': kanon_op.mean_dim}
