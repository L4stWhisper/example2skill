from task import input_t, output_t
import torch
import torch.nn.functional as F


def custom_kernel(data: input_t) -> output_t:
    """Exact 2D convolution (no padding, stride 1) via fp64 cuDNN."""
    input_tensor, kernel, output = data
    torch.backends.cudnn.allow_tf32 = False
    y = F.conv2d(input_tensor.double(), kernel.double(), stride=1, padding=0)
    output.copy_(y)
    return output
