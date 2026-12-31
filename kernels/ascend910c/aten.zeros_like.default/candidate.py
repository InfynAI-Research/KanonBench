import kanon_op

CUSTOM_KERNELS = {'aten.zeros_like.default': kanon_op.fill}
