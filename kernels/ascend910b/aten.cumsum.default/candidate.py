import kanon_op

CUSTOM_KERNELS = {'aten.cumsum.default': kanon_op.scan}
