import torch
import kanon_op


def _run(data, dim, descending):
    if (data.ndim != 1 or dim not in (-1, 0) or data.dtype != torch.int64
            or data.layout != torch.strided or not data.is_contiguous() or data.device.type != 'npu'
            or data.numel() >= 2**30):
        raise ValueError('expected contiguous NPU int64 vector and valid sort configuration')
    vals = torch.empty_like(data)
    inds = torch.empty_like(data)
    if data.numel():
        count = data.numel()
        blocks = min(48, (count + 15) // 16)
        span = ((count + 16 * blocks - 1) // (16 * blocks)) * 16
        size = 80 if count <= 16 else 80 + blocks * (16 + 2 * span)
        tasks = torch.empty(size, dtype=torch.int32, device=data.device)
        pitch = ((count + 7) // 8 + 16) * 8
        scratch = torch.empty(4 * pitch, dtype=data.dtype, device=data.device)
        stream = torch.npu.current_stream(data.device)
        kanon_op.launch_prepare(stream.npu_stream, data.data_ptr(), vals.data_ptr(), inds.data_ptr(),
                    tasks.data_ptr(), scratch.data_ptr(), count, int(bool(descending)) | (int(data.is_neg()) << 1))
    return vals, inds


def candidate(self, dim=-1, descending=False):
    return _run(self, dim, descending)

CUSTOM_KERNELS = {'aten.sort.default': candidate}
