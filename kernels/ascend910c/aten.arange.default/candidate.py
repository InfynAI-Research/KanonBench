import torch
import torch_npu
import kanon_op
_native = kanon_op
_specialize = True

def _allocate(end, dtype, layout, device, pin_memory):
    if dtype not in (None, torch.int64) or layout not in (None, torch.strided) or pin_memory:
        raise ValueError('expected strided unpinned int64 output')
    if not isinstance(end, int) or not 0 <= end <= 16777216:
        raise ValueError('unsupported integer end')
    output = torch.empty((end,), dtype=torch.int64, device=device or 'npu:0')
    if output.device.type != 'npu':
        raise ValueError('expected NPU device')
    return output

def control(end, *, dtype=None, layout=None, device=None, pin_memory=False):
    output = _allocate(end, dtype, layout, device, pin_memory)
    if end:
        _native.dispatch(output, _specialize)
    return output

def candidate(end, *, dtype=None, layout=None, device=None, pin_memory=False):
    if dtype not in (None, torch.int64) or layout not in (None, torch.strided) or pin_memory:
        raise ValueError('expected strided unpinned int64 output')
    if not isinstance(end, int) or not 0 <= end <= 16777216:
        raise ValueError('unsupported integer end')
    index = 0
    if device:
        selected = device if isinstance(device, torch.device) else torch.device(device)
        if selected.type != 'npu':
            raise ValueError('expected NPU device')
        index = -1 if selected.index is None else selected.index
    return _native.allocate_launch(end, index, _specialize)
ROUND2_KERNELS = {'aten.arange.default': candidate}
CUSTOM_KERNELS = {'aten.arange.default': _native.candidate}
