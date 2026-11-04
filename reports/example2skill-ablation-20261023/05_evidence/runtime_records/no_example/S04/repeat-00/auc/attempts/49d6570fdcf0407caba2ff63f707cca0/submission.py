from task import input_t, output_t
import torch
import torch.nn.functional as F


def custom_kernel(data: input_t) -> output_t:
    """2D convolution (no padding, stride 1) using the cuDNN library path.

    For large kernels the NCHW fp32 cuDNN plan is extremely slow on this GPU,
    while the channels-last plan reaches tensor-core-class throughput with
    fp32-level accuracy.  cudnn.benchmark is enabled transiently so the fast
    plan is selected; the previous flags are restored before returning.
    """
    input_tensor, kernel, output = data
    old_benchmark = torch.backends.cudnn.benchmark
    old_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    try:
        if kernel.shape[-1] >= 8:
            x = input_tensor.to(memory_format=torch.channels_last)
            w = kernel.to(memory_format=torch.channels_last)
        else:
            x = input_tensor
            w = kernel
        y = F.conv2d(x, w, stride=1, padding=0)
    finally:
        torch.backends.cudnn.benchmark = old_benchmark
        torch.backends.cudnn.allow_tf32 = old_tf32
    output[...] = y
    return output
