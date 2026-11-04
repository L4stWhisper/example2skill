from task import input_t, output_t
import torch
import torch.nn.functional as F


def custom_kernel(data: input_t) -> output_t:
    """2D convolution (no padding, stride 1) via cuDNN in default fp32 math mode."""
    input_tensor, kernel, output = data
    output[...] = F.conv2d(input_tensor, kernel, stride=1, padding=0)
    return output
