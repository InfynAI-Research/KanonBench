import torch
import kanon_op

def _load():
    module = kanon_op
    module.accepted_dims = ([-1], (-1,), -1)
    module.accepted_dtypes = (None, torch.float32)
    return module
_native = _load()
_run = _native.run

def candidate(self, dim, keepdim=False, *, dtype=None):
    if dim not in ([-1], (-1,), -1) or not keepdim or dtype not in (None, torch.float32):
        raise ValueError('Expected FP32 last-axis keepdim reduction')
    return _run(self)
CUSTOM_KERNELS = {'aten.mean.dim': _native.mean}
