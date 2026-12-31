import kanon_op

CUSTOM_KERNELS = {'aten.mul.Tensor': kanon_op.run}
