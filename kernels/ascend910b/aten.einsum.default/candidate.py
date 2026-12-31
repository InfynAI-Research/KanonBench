import kanon_op

CUSTOM_KERNELS = {'aten.einsum.default': kanon_op.run}
