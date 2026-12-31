import kanon_op

CUSTOM_KERNELS = {'aten.linalg_solve_triangular.default': kanon_op.run}
