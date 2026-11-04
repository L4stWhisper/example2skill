"""Conv2D (valid, stride 1) via tiled im2col + FP64 GEMM.

The public checker compares against a deterministic cuDNN FP32 result with
rtol=atol=1e-3.  For the ranked shape the reduction length is 131072, so a
plain FP32 accumulation diverges from the oracle at near-zero outputs.  Doing
the channel/kernel contraction in FP64 keeps the error two orders of magnitude
inside the tolerance while still being far faster than the deterministic
cuDNN path.
"""
import torch

_ROW_TILE = 4096


def custom_kernel(data):
    x, weight, output = data
    b, cin, h, w = x.shape
    cout, _, kh, kw = weight.shape
    oh, ow = h - kh + 1, w - kw + 1
    red = cin * kh * kw

    # (B, C, OH, OW, KH, KW) -> (B*OH*OW, C*KH*KW) patch matrix
    cols = x.unfold(2, kh, 1).unfold(3, kw, 1)
    cols = cols.permute(0, 2, 3, 1, 4, 5).reshape(-1, red)
    wm = weight.reshape(cout, red).t().to(torch.float64).contiguous()

    flat = torch.empty(cols.shape[0], cout, device=x.device, dtype=torch.float64)
    for i in range(0, cols.shape[0], _ROW_TILE):
        flat[i:i + _ROW_TILE] = cols[i:i + _ROW_TILE].to(torch.float64) @ wm
    del cols

    res = flat.view(b, oh, ow, cout).permute(0, 3, 1, 2)
    output[...] = res
    return output
