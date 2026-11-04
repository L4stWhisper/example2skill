from task import input_t, output_t
import torch
import torch.nn.functional as F

# Match the reference numerics: the oracle runs with cuDNN TF32 disabled.
torch.backends.cudnn.allow_tf32 = False


def custom_kernel(data: input_t) -> output_t:
    input_tensor, kernel, output = data
    out = F.conv2d(input_tensor, kernel, stride=1, padding=0)
    output[...] = out
    return output
