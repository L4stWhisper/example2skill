"""FFT overlap-save Conv2D for the public conv2d_v2 contract.

Strategy
--------
For large square kernels the direct algorithm costs C^2*K^2 MACs per output
pixel.  An overlap-save FFT scheme costs O(C^2 * T^2 / (T-K+1)^2) per output
pixel, which is roughly 500x less arithmetic at K=32.  We:

  * zero-pad the input by (K-1) on the top/left so every T x T tile is a
    contiguous view of real samples (no per-tile gather);
  * forward real 2-D FFT of all tiles at once (batch = B*C*tiles);
  * contract the channel axis in the frequency domain with a batched matrix
    multiply, using the kernel spectrum that is rebuilt inside the measured
    call (weights change every scoring iteration);
  * inverse real 2-D FFT, drop the circularly contaminated K-1 border of each
    tile, and scatter the valid (T-K+1)^2 interior into the output.

Only shape-keyed scratch buffers are cached.  Anything unexpected in the
input falls back to the plain library convolution.
"""

import math

import torch
import torch.nn.functional as F

# Match the oracle's numerics family (fp32, no TF32) on the fallback path.
torch.backends.cudnn.allow_tf32 = False

_PLANS = {}


def _next_fast(n):
    """Smallest 2^a * 3^b * 5^c >= n (cuFFT-friendly, also good for bmm)."""
    best = 1 << 62
    p2 = 1
    limit = 2 * n + 1
    while p2 < limit:
        p3 = p2
        while p3 < limit:
            p5 = p3
            while p5 < limit:
                if p5 >= n and p5 < best:
                    best = p5
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best


def _plan(B, C, S, K, T, device):
    key = (B, C, S, K, T, device.type, device.index)
    st = _PLANS.get(key)
    if st is not None:
        return st
    step = T - K + 1
    out_hw = S - K + 1
    nt = (out_hw + step - 1) // step
    plaza = nt * nt
    st = {
        "step": step,
        "nt": nt,
        "out_hw": out_hw,
        "T": T,
        "P": plaza,
        "nbin": T * (T // 2 + 1),
        "xp": torch.zeros(B, C, S + T, S + T, device=device, dtype=torch.float32),
        "big": torch.empty(B, C, nt * step, nt * step, device=device, dtype=torch.float32),
        "wp": torch.zeros(C, C, T, T, device=device, dtype=torch.float32),
        "Wf": torch.empty(T * (T // 2 + 1), C, C, device=device, dtype=torch.complex64),
    }
    _PLANS[key] = st
    return st


def _fft_conv2d(x, w, out):
    B, C, S, _ = x.shape
    K = w.shape[2]
    T = _next_fast(2 * K)
    st = _plan(B, C, S, K, T, x.device)
    step = st["step"]
    nt = st["nt"]
    P = st["P"]
    nbin = st["nbin"]

    xp = st["xp"]
    xp[:, :, :S, :S] = x
    tiles = xp.unfold(2, T, step).unfold(3, T, step)[:, :, :nt, :nt]

    X = torch.fft.rfft2(tiles.contiguous())

    wp = st["wp"]
    wp[:, :, :K, :K] = torch.flip(w, dims=(2, 3))
    W = torch.fft.rfft2(wp)
    Wf = st["Wf"]
    Wf.copy_(W.permute(2, 3, 0, 1).reshape(nbin, C, C))

    Xf = X.permute(0, 4, 5, 1, 2, 3).reshape(B, nbin, C, P)
    Yf = torch.matmul(Wf.unsqueeze(0), Xf)
    Y = Yf.reshape(B, T, T // 2 + 1, C, nt, nt).permute(0, 3, 4, 5, 1, 2)
    y = torch.fft.irfft2(Y, s=(T, T))

    big = st["big"]
    H = big.shape[2]
    Wd = big.shape[3]
    bv = big.as_strided(
        (B, C, nt, nt, step, step),
        (C * H * Wd, H * Wd, nt * step * step, step, nt * step, 1),
    )
    bv.copy_(y[:, :, :, :, K - 1:K - 1 + step, K - 1:K - 1 + step])
    o = st["out_hw"]
    out.copy_(big[:, :, :o, :o])
    return out


def custom_kernel(data):
    x, w, out = data
    try:
        if (
            x.is_cuda
            and x.dtype == torch.float32
            and w.dtype == torch.float32
            and x.dim() == 4
            and w.dim() == 4
            and x.is_contiguous()
            and w.is_contiguous()
            and x.shape[2] == x.shape[3]
            and w.shape[2] == w.shape[3]
            and w.shape[0] == w.shape[1] == x.shape[1]
            and x.shape[2] >= w.shape[2]
            and out.shape[1] == x.shape[1]
        ):
            return _fft_conv2d(x, w, out)
    except Exception:
        pass
    out[...] = F.conv2d(x, w, stride=1, padding=0)
    return out
