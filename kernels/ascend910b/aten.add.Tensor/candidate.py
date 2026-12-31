import kanon_op

CUSTOM_KERNELS = {'aten.add.Tensor': kanon_op.run}
