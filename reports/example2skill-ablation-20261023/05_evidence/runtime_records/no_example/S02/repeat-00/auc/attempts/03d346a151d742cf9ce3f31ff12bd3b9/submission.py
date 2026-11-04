"""Conv2D (valid, stride 1) via FFT along the width axis + batched GEMM.

PyTorch's ``conv2d`` on this GPU spends ~3 s on the ranked shape because the
reduction length is C*K*K = 131072 and cuDNN's deterministic FP32 path is far
from the roofline.  Transforming only the width axis (the axis the kernel
slides over most cheaply) turns the ``KW`` taps into a complex pointwise
product, which collapses the per-output reduction from C*K*K to C*K complex
multiply-adds, i.e. a ~K/2 factor fewer FLOPs.

Formulation (correlation, matching ``conv2d``):
    Xf[b,c,y,f]  = rfft_W(x[b,c,y,:], n)
    Wf[o,c,kh,f] = rfft_W(flip(w[o,c,kh,:]), n)
    Y[o,y,f]     = sum_{c,kh} Wf[o,c,kh,f] * Xf[b,c,y+kh,f]
    out          = irfft(Y)[..., KW-1 : KW-1+OW]

The channel/kh contraction is a single batched GEMM per frequency row, so no
Python loop over channels or tiles is needed.  FP64 is used for the transform
and the contraction: the oracle is a deterministic cuDNN FP32 result whose own
rounding error is already ~6e-4 on this reduction length, so a plain FP32 FFT
product lands outside the 1e-3 tolerance at near-zero outputs.
"""
import torch

_FAST_CACHE = {}


def _fast_size(n):
    """Smallest 2^a*3^b*5^c >= n (cuFFT-friendly sizes)."""
    best = _FAST_CACHE.get(n)
    if best is not None:
        return best
    v = 1 << max(0, (n - 1).bit_length())
    best = v
    p5 = 1
    for _ in range(0, 12):
        p35 = p5
        for _ in range(0, 10):
            cur = p35
            while cur < n:
                cur *= 2
            if cur < best:
                best = cur
            if p35 > (1 << 40):
                break
            p35 *= 3
        p5 *= 5
        if p5 > (1 << 40):
            break
    _FAST_CACHE[n] = best
    return best


def custom_kernel(data):
    x, weight, output = data
    b, cin, h, w = x.shape
    cout, _, kh, kw = weight.shape
    oh, ow = h - kh + 1, w - kw + 1
    n = _fast_size(w + kw - 1)
    nf = n // 2 + 1

    # width-axis spectra (zero padded to n); no manual padding needed
    xd = x.to(torch.float64)
    xf = torch.fft.rfft(xd, n=n, dim=3)                       # (B,C,H,nf)
    wd = torch.flip(weight, [3]).to(torch.float64)
    wf = torch.fft.rfft(wd, n=n, dim=3)                      # (O,C,KH,nf)
    del xd, wd

    # (B,C,OH,KH,nf) view of the KH overlapping row windows, no copy yet
    xv = xf.as_strided(
        (b, cin, oh, kh, nf),
        (xf.stride(0), xf.stride(1), xf.stride(2), xf.stride(2), 1),
    )
    # (nf, C*KH, B*OH)  -- one copy, layout ready for the batched GEMM
    xm = xv.permute(4, 1, 3, 0, 2).reshape(nf, cin * kh, b * oh)
    del xv, xf
    wm = wf.permute(3, 0, 1, 2).reshape(nf, cout, cin * kh)
    del wf

    acc = torch.bmm(wm, xm)                                  # (nf,O,B*OH)
    del xm, wm
    acc = acc.view(nf, cout, b, oh).permute(2, 1, 3, 0).contiguous()
    res = torch.fft.irfft(acc, n=n, dim=3)                   # (B,O,OH,n)
    del acc
    output[...] = res[..., kw - 1:kw - 1 + ow]
    return output
