import kanon_op

CUSTOM_KERNELS = {'aten.contiguous.default': kanon_op.run}
