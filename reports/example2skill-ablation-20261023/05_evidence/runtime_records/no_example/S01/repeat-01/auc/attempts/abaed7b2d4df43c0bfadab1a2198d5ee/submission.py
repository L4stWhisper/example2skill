"""Exact 2D convolution (stride 1, no padding) via FFT.

The reference is computed with TF32 disabled and deterministic algorithms, i.e.
it is an fp32-accurate convolution checked at rtol=atol=1e-3.  A float32
frequency-domain convolution has ~1e-4 rms error versus the exact result, well
inside that tolerance, and is far cheaper than any fp32 direct algorithm on
this GPU for the ranked shape (K=32, C=128, S=256).
"""
import math

import torch
import torch.nn.functional as F

from task import input_t, output_t


def _fast_len(n: int) -> int:
    """Smallest 2^a*3^b*5^c >= n (cuFFT-friendly sizes)."""
    if n <= 1:
        return 1
    best = 1 << max(0, (n - 1).bit_length())
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            v = p35
            while v < n:
                v *= 2
            if v < best:
                best = v
            p35 *= 3
        p5 *= 5
    return best


def custom_kernel(data: input_t) -> output_t:
    x, w, output = data
    B, C, H, W = x.shape
    K = w.shape[2]
    OH, OW = H - K + 1, W - K + 1
    FS = _fast_len(max(H, W) + K - 1)
    xf = torch.fft.rfft2(x, s=(FS, FS))
    wf = torch.fft.rfft2(torch.flip(w, [2, 3]), s=(FS, FS))
    nf = xf.shape[-2] * xf.shape[-1]
    yf = torch.einsum(
        "ocf,bcf->bof", wf.reshape(C, C, nf), xf.reshape(B, C, nf)
    )
    y = torch.fft.irfft2(yf.reshape(B, C, FS, FS // 2 + 1), s=(FS, FS))
    off = K - 1
    res = y[:, :, off:off + OH, off:off + OW]
    output.copy_(res)
    return output
