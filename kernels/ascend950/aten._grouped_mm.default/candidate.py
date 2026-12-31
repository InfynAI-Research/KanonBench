import kanon_op

CUSTOM_KERNELS = {'aten._grouped_mm.default': kanon_op.run}
