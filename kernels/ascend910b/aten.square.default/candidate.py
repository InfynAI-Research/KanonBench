import torch_npu
import kanon_op

def _load():
    module = kanon_op
    return module.square
candidate = _load()
CUSTOM_KERNELS = {'aten.square.default': candidate}
