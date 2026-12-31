import kanon_op

CUSTOM_KERNELS = {'aten.sub.Tensor': kanon_op.run}
