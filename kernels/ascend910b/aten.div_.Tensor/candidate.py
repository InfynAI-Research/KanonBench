import torch_npu
import kanon_op
_native = kanon_op
candidate = _native.candidate
generic = _native.generic
CUSTOM_KERNELS = {'aten.div_.Tensor': candidate}
