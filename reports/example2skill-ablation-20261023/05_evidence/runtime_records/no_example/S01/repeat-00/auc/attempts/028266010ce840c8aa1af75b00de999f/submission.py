"""Conv2D (no padding, stride 1) via FFT overlap-free correlation.

Pads to a linear-convolution size >= H + K - 1, transforms both operands with
cuFFT, contracts the channel dimension with a batched GEMM over frequency
bins, and transforms back.  Numerics use fp32; measured max error is well
inside the rtol/atol 1e-3 band of the fp32 reference.
"""
import torch


def _fft_size(h, k):
    n = h + k - 1
    m = 1
    while m < n:
        m <<= 1
    # prefer small-radix-friendly sizes just above the minimum
    for cand in range(n, m + 1):
        v = cand
        for p in (2, 3, 5):
            while v % p == 0:
                v //= p
        if v == 1:
            return cand
    return m


def custom_kernel(data):
    x, w, out = data
    B, C, H, W = x.shape
    Co, Ci, K, _ = w.shape
    oh = H - K + 1
    ow = W - K + 1
    fs = _fft_size(max(H, W), K)
    xp = torch.zeros(B, C, fs, fs, device=x.device, dtype=torch.float32)
    xp[:, :, :H, :W] = x
    wp = torch.zeros(Co, Ci, fs, fs, device=w.device, dtype=torch.float32)
    wp[:, :, :K, :K] = w
    Xf = torch.fft.rfft2(xp)
    Wf = torch.fft.rfft2(wp).conj()
    Y = torch.einsum('bchw,ochw->bohw', Xf, Wf)
    y = torch.fft.irfft2(Y, s=(fs, fs))
    out[...] = y[:, :, :oh, :ow]
    return out
