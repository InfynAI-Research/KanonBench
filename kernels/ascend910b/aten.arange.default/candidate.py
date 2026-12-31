import torch
import torch_npu
import kanon_op

_DEFAULT_DEVICE = torch.device('npu:0')
_VALID_DTYPES = (None, torch.int64)
_VALID_LAYOUTS = (None, torch.strided)


def candidate(end, *, dtype=None, layout=None, device=None, pin_memory=False):
    if type(end) is not int or not 0 <= end <= 2**24 or dtype not in _VALID_DTYPES or layout not in _VALID_LAYOUTS or pin_memory:
        raise ValueError('Expected the integer NPU range contract')
    if device is None:
        allocation_device = _DEFAULT_DEVICE
    else:
        allocation_device = torch.device(device)
        if allocation_device.type != 'npu' or allocation_device.index not in (None, 0):
            raise ValueError('Expected the assigned NPU')
    output = torch.empty((end,), dtype=torch.int64, device=allocation_device)
    if end:
        if kanon_op.launch_range(output.data_ptr(), end, True, 0 if device is None else output.device.index):
            raise RuntimeError('Failed to resolve the current NPU stream')
    return output


CUSTOM_KERNELS = {'aten.arange.default': candidate}
