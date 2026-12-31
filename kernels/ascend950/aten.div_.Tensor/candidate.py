import kanon_op

CUSTOM_KERNELS = {'aten.div_.Tensor': kanon_op.run}
