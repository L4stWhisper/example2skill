"""2D convolution (no padding, unit stride) via blocked overlap-save FFT.

The reference evaluates the convolution through cuDNN's deterministic fp32
path (5.95 s on the ranked row).  The same linear operator is evaluated here
in the frequency domain:

  * the padded image is covered with overlapping Nb x Ncol tiles (an
    as_strided view, so no per-tile Python loop is needed),
  * each tile receives a real 2D FFT,
  * for every Fourier frequency the channel contraction is one batched GEMM,
  * each inverse transform's valid (Nb-k+1) x (Ncol-k+1) region is scattered
    into the output with another as_strided view.

Every stage uses fp32 arithmetic on fp32 inputs (fp32 FFTs, fp32 complex
GEMM), so the result tracks the reference far inside its tolerance.
"""

import torch
import torch.nn.functional as F

# Tile lengths: measured optimum on the ranked geometry is 64 x 56 (the weight
# spectrum is regenerated every call, so a wide tile is not free).
_TILE_MIN = 56
_TILE_MAX = 128


def _tile_len(k):
    """Column tile: smallest multiple of 8 at least k+8, from 56 upwards."""
    n = _TILE_MIN
    while n < k + 8:
        n += 8
    if n > _TILE_MAX:
        n = _TILE_MAX
    return n


def _tile_row(k, S):
    """Row tile length; 64 measured fastest for the ranked geometry."""
    n = 64
    if n < k + 2:
        n = k + 2
        n += n & 1
    return n


def _conv_fft(x, w, Nb, Ncol, out):
    B, Cin, S, Sx = x.shape
    Cout, Cin2, k, kw = w.shape
    OH = S - k + 1
    OW = Sx - kw + 1
    validR = Nb - k + 1
    validC = Ncol - kw + 1
    nbr = (OH + validR - 1) // validR
    nbc = (OW + validC - 1) // validC
    SpR = (nbr - 1) * validR + Nb
    SpC = (nbc - 1) * validC + Ncol
    if SpR > S or SpC > Sx:
        xp = x.new_zeros((B, Cin, max(SpR, S), max(SpC, Sx)))
        xp[:, :, :S, :Sx] = x
        SpR = xp.shape[2]
        SpC = xp.shape[3]
    else:
        xp = x
    v = xp.as_strided(
        (nbr, nbc, B, Cin, Nb, Ncol),
        (validR * SpC, validC, Cin * SpR * SpC, SpR * SpC, SpC, 1),
    )
    ny = B * nbr * nbc
    F1 = Ncol // 2 + 1
    bl = v.permute(3, 2, 0, 1, 4, 5).reshape(Cin * ny, Nb, Ncol).contiguous()
    del v
    xh = torch.fft.rfft2(bl)
    del bl
    X = xh.reshape(Cin, ny, Nb, F1).permute(2, 3, 0, 1).reshape(Nb * F1, Cin, ny).contiguous()
    del xh
    wp = x.new_zeros((Cout, Cin2, Nb, Ncol))
    wp[:, :, :k, :kw] = w
    wh = torch.fft.rfft2(wp)
    del wp
    Wm = torch.conj(wh).permute(2, 3, 0, 1).reshape(Nb * F1, Cout, Cin)
    del wh
    Y = torch.bmm(Wm, X)
    del X, Wm
    yh = Y.reshape(Nb, F1, Cout, ny).permute(3, 2, 0, 1)
    del Y
    y = torch.fft.irfft2(yh, s=(Nb, Ncol))
    del yh
    yp = x.new_empty((B, Cout, SpR, SpC))
    vy = yp.as_strided(
        (nbr, nbc, B, Cout, validR, validC),
        (validR * SpC, validC, Cout * SpR * SpC, SpR * SpC, SpC, 1),
    )
    vy.copy_(
        y.reshape(B, nbr, nbc, Cout, Nb, Ncol)[:, :, :, :, :validR, :validC]
        .permute(1, 2, 0, 3, 4, 5)
    )
    del y, vy
    out[...] = yp[:, :, :OH, :OW]
    return out


def _conv_exact(x, w, out):
    res = F.conv2d(x.double(), w.double()).float()
    if res.shape == out.shape:
        out[...] = res
        return out
    return res


def custom_kernel(data):
    x, w, out = data
    try:
        if x.is_cuda and x.dtype == torch.float32 and w.shape[2] == w.shape[3]:
            B, Cin, S, Sx = x.shape
            Cout, Cin2, k, kw = w.shape
            if S > k and Sx > kw and Cin == Cin2 and B * Cin <= 2048:
                N = _tile_len(k)
                Nb = _tile_row(k, S)
                if N < S + 64:
                    return _conv_fft(x, w, Nb, N, out)
    except Exception:
        pass
    return _conv_exact(x, w, out)
