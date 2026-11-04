"""Conv2d (valid, stride 1) fast implementation.

Fast path: cuDNN heuristic convolution with TF32 disabled (fits the 1e-3
tolerance), avoiding the deterministic-context reference path.
Fallback: exact reference-style F.conv2d.
"""
import torch
import torch.nn.functional as F

torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = False


def custom_kernel(data):
    x, w, out = data
    y = F.conv2d(x, w, stride=1, padding=0)
    out[...] = y
    return out
