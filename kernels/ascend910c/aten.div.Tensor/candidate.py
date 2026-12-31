import torch
import torch_npu
import kanon_op


def _run(self, other, blocks):
    if self.device.type != 'npu' or not self.is_contiguous():
        raise ValueError('expected contiguous NPU input')
    count = self.numel()
    divisor_ptr = 0
    divisor = 1.0
    if isinstance(other, torch.Tensor):
        if self.dtype != torch.float32 or other.dtype != torch.int64 or other.shape != self.shape or other.device != self.device or not other.is_contiguous():
            raise ValueError('expected matching contiguous int64 denominators')
        mode, blocks, alignment = 2, 16, 8
        divisor_ptr = other.data_ptr()
    else:
        divisor = float(other)
        if self.dtype == torch.float32:
            mode, alignment = 0, 8
        elif self.dtype == torch.bfloat16:
            mode, blocks, alignment = 1, 32, 16
        else:
            raise ValueError('unsupported numerator dtype')
    if count % alignment:
        raise ValueError('unaligned element count')
    output = torch.empty_like(self)
    stream = torch.npu.current_stream(self.device).npu_stream
    kanon_op._c_launch_div(stream, self.data_ptr(), divisor_ptr, output.data_ptr(), count, divisor, mode, blocks)
    return output


def candidate(self, other):
    if self.dtype == torch.float32 and not isinstance(other, torch.Tensor):
        return kanon_op.scalar_div(self, other)
    return _run(self, other, 1)

candidate = kanon_op.make_entry(_run, candidate, 1)
CUSTOM_KERNELS = {'aten.div.Tensor': candidate}
