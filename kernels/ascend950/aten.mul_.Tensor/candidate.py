import torch
import torch_npu
import kanon_op


def _arm(self, other, decode_blocks):
    count = self.numel()
    blocks = decode_blocks if count <= 5376 else 56
    status = kanon_op.aclrtlaunch_scale_inplace(blocks, torch_npu._C._npu_getCurrentRawStream(self.device.index),
                       self.data_ptr(), other.data_ptr(), count)
    if status:
        raise RuntimeError(f'scale_inplace launch failed: {status}')
    return self


def candidate(self, other):
    return _arm(self, other, 1)

CUSTOM_KERNELS = {'aten.mul_.Tensor': candidate}
