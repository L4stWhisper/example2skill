from task import input_t, output_t
import torch
import torch.nn.functional as F


def custom_kernel(data: input_t) -> output_t:
    """2D convolution (no padding, stride 1) in fp32 with TF32 disabled."""
    input_tensor, kernel, output = data
    prev = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        output[...] = F.conv2d(input_tensor, kernel, stride=1, padding=0)
    finally:
        torch.backends.cudnn.allow_tf32 = prev
    return output
