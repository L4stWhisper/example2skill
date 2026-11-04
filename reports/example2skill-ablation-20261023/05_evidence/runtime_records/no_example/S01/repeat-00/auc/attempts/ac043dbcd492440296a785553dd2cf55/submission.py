"""Conv2D (no padding, stride 1) as im2col + chunked fp32 GEMM.

Chunking the reduction keeps the fp32 accumulation error far below the
rtol/atol 1e-3 band of the reference on every shape.
"""
import torch
import torch.nn.functional as F

CHUNK = 1024


def custom_kernel(data):
    x, w, out = data
    B, C, H, W = x.shape
    Co, Ci, K, _ = w.shape
    oh = H - K + 1
    ow = W - K + 1
    R = Ci * K * K
    cols = F.unfold(x, K)                 # (B, R, oh*ow)
    wflat = w.reshape(Co, R)
    if R <= CHUNK:
        y = torch.matmul(wflat, cols)
    else:
        acc = None
        for r0 in range(0, R, CHUNK):
            part = torch.matmul(wflat[:, r0:r0 + CHUNK], cols[:, r0:r0 + CHUNK])
            acc = part if acc is None else acc + part
        y = acc
    out[...] = y.reshape(B, Co, oh, ow)
    return out
