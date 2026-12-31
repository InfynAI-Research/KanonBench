import kanon_op

CUSTOM_KERNELS = {'aten.masked_fill.Scalar': kanon_op.run}
