"""Conv2D (valid, stride 1) via strip-wise 2D FFT + one batched GEMM.

Baseline ``F.conv2d`` needs ~3 s on the ranked shape (B=1,C=128,K=32,S=256):
the reduction is C*K*K = 131072 FP32 multiply-adds per output and the
deterministic cuDNN path is far off the roofline.  Frequency-domain convolution
turns the kernel taps into a pointwise product: per output element the work
drops to C complex multiply-adds (times a log factor for the transforms).

Design:
  * The image is processed in horizontal strips of ~32 output rows.  Each strip
    is zero padded to (nfu, nv) = (fast size for strip+KH-1, fast size for
    W+KW-1) and transformed with rfft2, so both spatial axes of the kernel are
    handled by the pointwise product (no separate shift-add loop).
  * The (cin -> cout) contraction, for every one of the nfu*nfv frequencies, is
    a single batched GEMM of shape (O,C) @ (C, B*strips), i.e. one cuBLAS call
    for the whole convolution.
  * Complex128 is used for the transforms and the contraction.  The oracle is a
    deterministic cuDNN FP32 result whose own rounding error already reaches
    ~6e-4 (absolute) on this 131072-long reduction; a plain FP32/FP16/bf16
    product lands 2-400x outside the rtol=atol=1e-3 tolerance, while the FP64
    path peaks at ~0.33 of the allowed error.
  * The scratch tensors are per-call (weights are regenerated per timing run, so
    their spectra must be recomputed inside the measured call).
"""
import torch

_TARGET_STRIP = 32


def _fast_size(n):
    """Smallest 2^a * 3^b * 5^c >= n (cuFFT-friendly)."""
    best = 1
    while best < n:
        best *= 2
    p5 = 1
    for _ in range(12):
        p35 = p5
        for _ in range(12):
            cur = p35
            while cur < n:
                cur *= 2
            if cur < best:
                best = cur
            p35 *= 3
        p5 *= 5
    return best


def custom_kernel(data):
    x, weight, output = data
    b, cin, h, w = x.shape
    cout, _, kh, kw = weight.shape
    oh, ow = h - kh + 1, w - kw + 1

    nv = _fast_size(w + kw - 1)               # transform length along width
    nfu = _fast_size(_TARGET_STRIP + kh - 1)  # transform length along height
    hs = nfu - kh + 1                         # usable output rows per strip
    ns = (oh + hs - 1) // hs                  # number of strips
    nfv = nv // 2 + 1
    nfh = nfu // 2 + 1

    # kernel spectrum: flip both spatial axes (convolution, not correlation)
    kp = torch.zeros(cout, cin, nfu, nv, device=x.device, dtype=torch.float64)
    kp[..., :kh, :kw] = torch.flip(weight, [2, 3])
    kf = torch.fft.rfft2(kp)
    del kp

    # strips of the image, zero padded to the transform size
    xp = torch.zeros(ns * b, cin, nfu, nv, device=x.device, dtype=torch.float64)
    for s in range(ns):
        st = s * hs
        rows = min(h - st, nfu)
        if rows <= 0:
            break
        xp[s * b:(s + 1) * b, :, :rows, :w] = x[:, :, st:st + rows, :]
    xs = torch.fft.rfft2(xp)
    del xp

    # one batched GEMM for all frequencies: (nfu*nfv, O, C) @ (..., C, B*ns)
    xb = xs.permute(2, 3, 1, 0).reshape(nfu * nfv, cin, ns * b)
    del xs
    kb = kf.permute(2, 3, 0, 1).reshape(nfu * nfv, cout, cin)
    del kf
    acc = torch.bmm(kb, xb)
    del kb, xb

    yf = acc.view(nfu, nfv, cout, ns * b).permute(3, 2, 0, 1).contiguous()
    del acc
    res = torch.fft.irfft2(yf, s=(nfu, nv))
    del yf
    res = res[..., kh - 1:kh - 1 + hs, kw - 1:kw - 1 + ow].view(ns, b, cout, hs, ow)

    for s in range(ns):
        st = s * hs
        take = min(hs, oh - st)
        output[:, :, st:st + take, :] = res[s, :, :, :take, :]
    return output
