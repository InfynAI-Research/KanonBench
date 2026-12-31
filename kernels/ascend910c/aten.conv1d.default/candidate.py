import kanon_op

CUSTOM_KERNELS = {'aten.conv1d.default': kanon_op.run}
