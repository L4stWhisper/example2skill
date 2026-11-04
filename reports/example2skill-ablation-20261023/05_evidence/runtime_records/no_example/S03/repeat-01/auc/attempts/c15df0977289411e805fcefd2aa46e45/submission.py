from task import input_t, output_t
import torch
import torch.nn.functional as F

_ALLOW_TF32 = False
_DET = False


def custom_kernel(data: input_t) -> output_t:
    input_tensor, kernel, output = data
    prev_tf32 = torch.backends.cudnn.allow_tf32
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.allow_tf32 = _ALLOW_TF32
    torch.backends.cudnn.deterministic = _DET
    torch.backends.cudnn.benchmark = True
    try:
        res = F.conv2d(input_tensor, kernel, stride=1, padding=0)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench
    output[...] = res
    return output
