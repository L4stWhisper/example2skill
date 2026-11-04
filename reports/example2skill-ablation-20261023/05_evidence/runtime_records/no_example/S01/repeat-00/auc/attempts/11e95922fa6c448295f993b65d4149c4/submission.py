"""Im2col + GEMM Conv2D (no padding, stride 1)."""
import torch
import torch.nn.functional as F


def custom_kernel(data):
    x, w, out = data
    B, C, H, W = x.shape
    Co, Ci, K, _ = w.shape
    oh = H - K + 1
    ow = W - K + 1
    cols = F.unfold(x, K)                 # (B, C*K*K, oh*ow)
    wflat = w.reshape(Co, Ci * K * K)     # (Co, C*K*K)
    if B == 1:
        y = torch.mm(wflat, cols[0])
    else:
        y = torch.bmm(wflat.expand(B, -1, -1), cols)
    out[...] = y.reshape(B, Co, oh, ow)
    return out
