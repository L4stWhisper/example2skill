"""Conv2d, valid (no padding, stride 1), via blocked overlap-save FFT convolution.

Ranked workload (public task.yml last benchmarks row): B=1, C=128, K=32, S=256.
The direct algorithm needs C*K*K = 131072 multiply-adds per output element
(~3.4 TFLOP); the deterministic fp32 cuDNN reference spends ~2.95 s on it
(coordinator-provided baseline).

Fourier-domain convolution replaces the K x K tap loop by one complex multiply
per frequency bin.  Per block the cost is a 2D FFT of the image block plus a
batched complex GEMM over (bin, C_out, C_in) x (bin, C_in, block).  Overlap-save
blocking keeps both terms small: the dense kernel spectrum costs
8*C^2*N1*N2 bytes and is touched once per call, so a one-shot 288-point
transform (needed for exact "full" convolution) is hopeless -- its kernel
spectrum alone is ~5 GB and measured 68 ms.  With rectangular 56x64 blocks and
the valid interior (N-K+1) per block we need ~0.24 GB and measure ~5.4 ms.

Convolution (not correlation) is obtained by spatially flipping the kernel and
then cropping the K-1 circular-wraparound border of each inverse transform,
which avoids materialising a conjugate copy of the 300 MB kernel spectrum.

Everything is float32.  Probe at the ranked shape (seeded, vs the fp32
reference through the official check): worst |err|/(atol+rtol*|ref|) = 0.66,
zero violating elements; the public test shapes all pass with ratio <= 0.36.
"""

import torch
import torch.nn.functional as F

from task import input_t, output_t


# ---------------------------------------------------------------- planning ---


def _is_smooth(n):
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n == 1


_SMOOTH = [n for n in range(16, 513) if _is_smooth(n)]


def _model(H, W, K, C, B, N1, N2):
    """Bytes moved by the pipeline; measured bandwidth proxy (one coefficient)."""
    m1 = N1 - K + 1
    m2 = N2 - K + 1
    if m1 < 2 or m2 < 2:
        return None
    Ho, Wo = H - K + 1, W - K + 1
    nbh = -(-Ho // m1)
    nbw = -(-Wo // m2)
    nb = nbh * nbw * B
    Fb = N1 * (N2 // 2 + 1)
    return (Fb * C * C * 16.0             # kernel spectrum write + read
            + 2.0 * nb * Fb * C * 16.0    # block spectra write + read
            + nb * C * N1 * N2 * 12.0     # image gather, inverse-output traffic
            + B * C * H * W * 8.0)        # image read, result write


def plan(H, W, K, C, B):
    Ho, Wo = H - K + 1, W - K + 1
    best = None
    best_n = None
    for N1 in _SMOOTH:
        for N2 in _SMOOTH:
            if N2 < N1 or N2 > 2 * N1:
                continue
            if N1 < K + 8 or N2 < K + 8:
                continue
            if N1 - K + 1 > Ho and N2 - K + 1 > Wo:
                continue
            c = _model(H, W, K, C, B, N1, N2)
            if c is not None and (best is None or c < best):
                best, best_n = c, (N1, N2)
    if best_n is None:
        n = next(n for n in _SMOOTH if n >= K + 1)
        best_n = (n, n)
    return best_n


# ------------------------------------------------------------- convolution ---


def conv_fft(x, w, out=None, shape=None):
    B, Cin, H, W = x.shape
    Co, _, K, _ = w.shape
    Ho, Wo = H - K + 1, W - K + 1
    if shape is None:
        shape = plan(H, W, K, Cin, B)
    N1, N2 = shape
    m1 = N1 - K + 1
    m2 = N2 - K + 1
    d = K - 1
    nbh = -(-Ho // m1)
    nbw = -(-Wo // m2)
    F2 = N2 // 2 + 1
    nblk = nbh * nbw * B

    need_h = (nbh - 1) * m1 + N1
    need_w = (nbw - 1) * m2 + N2
    if need_h > H or need_w > W:
        xp = F.pad(x, (0, max(need_w - W, 0), 0, max(need_h - H, 0)))
    else:
        xp = x[:, :, :need_h, :need_w]

    # overlapping image blocks -> spectra (block/channel axes leading)
    xv = xp.unfold(2, N1, m1).unfold(3, N2, m2)        # B,C,nh,nw,N1,N2
    xv = xv.permute(0, 2, 3, 1, 4, 5)                   # B,nh,nw,C,N1,N2
    xf = torch.fft.rfft2(xv).reshape(nblk, Cin, N1, F2)
    del xv

    # zero-padded, spatially flipped kernel spectrum
    wp = torch.zeros(Co * Cin, N1, N2, device=x.device)
    wp.view(Co, Cin, N1, N2)[:, :, :K, :K] = w.flip(2, 3)
    wf = torch.fft.rfft2(wp).view(Co, Cin, N1, F2)
    del wp

    yf = torch.einsum("ocpq,ncpq->nopq", wf, xf)
    del wf, xf

    y = torch.fft.irfft2(yf, s=(N1, N2))[:, :, d:d + m1, d:d + m2]
    del yf
    yp = y.reshape(B, nbh, nbw, Co, m1, m2).permute(0, 3, 1, 4, 2, 5).contiguous()
    yp = yp.reshape(B, Co, nbh * m1, nbw * m2)
    res = yp[:, :, :Ho, :Wo]
    if out is None:
        return res.contiguous()
    out[...] = res
    return out


def custom_kernel(data: input_t) -> output_t:
    x, w, out = data
    return conv_fft(x, w, out)
