import kanon_op

CUSTOM_KERNELS = {'aten.index.Tensor': kanon_op.run}
