"""conv2d (valid, stride 1, no padding) via tiled Fourier-domain correlation.

Why this shape-independent approach wins here: the reference is a float32
cuDNN convolution whose deterministic algorithm choice is extremely slow for
the ranked 256x256 / k=32 case (~6 s).  Computing the same correlation in the
Fourier domain is far cheaper, and doing the arithmetic in float64 /
complex128 makes the result closer to exact real arithmetic than the float32
reference itself, so the rtol=atol=1e-3 comparison passes with a wide margin.

Algorithm (overlap-save, 2-D):
  * choose an FFT tile L = k - 1 + T, with L a 7-smooth length, and process
    the image in T x T output tiles;
  * extract all tiles as one strided view, zero-pad the last tile row/column,
    and take a batched real 2-D FFT of the (tile, batch, channel) stack;
  * transform the spatially flipped kernel at the same size;
  * for every frequency bin (l, s) the remaining work is a matrix product
    over the channel axis, i.e. a single batched complex GEMM;
  * one batched inverse real 2-D FFT, then gather the valid T x T region of
    each tile back into the output.

Because the kernel is zero padded to L >= T + k - 1 and flipped, the circular
convolution per tile equals the linear correlation, so no wrap-around error
reaches the retained samples.
"""

import torch
import torch.fft as fft
import torch.nn.functional as F


def _smooth_ge(n, factors=(2, 3, 5, 7)):
    """Smallest 7-smooth integer >= n (keeps cuFFT on its fast path)."""
    def ok(v):
        for p in factors:
            while v % p == 0:
                v //= p
        return v == 1

    x = max(1, int(n))
    while True:
        if ok(x):
            return x
        x += 1


def _pow2_ge(n):
    x = 1
    while x < n:
        x *= 2
    return x


def _fft_length(n):
    """FFT length: prefer a power of two (cuFFT radix-2 path) when it costs
    at most 15% extra padding, else the next 7-smooth length."""
    smooth = _smooth_ge(n)
    pow2 = _pow2_ge(n)
    return pow2 if pow2 <= 1.15 * smooth else smooth


def _conv_fft_tiled(x, w):
    n, c, h, wd = x.shape
    o, _, k, _ = w.shape
    ho = h - k + 1
    wo = wd - k + 1
    tile = 32 if min(ho, wo) >= 32 else max(8, min(ho, wo))
    length = _fft_length(tile + k - 1)
    tile = min(length - k + 1, ho, wo)
    if tile < 8:
        tile = min(ho, wo)
        length = _fft_length(tile + k - 1)
        tile = min(tile, length - k + 1)
    half = length // 2 + 1
    ty = (ho + tile - 1) // tile
    tx = (wo + tile - 1) // tile
    count = ty * tx
    off = k - 1

    hpad = (ty - 1) * tile + length
    wpad = (tx - 1) * tile + length
    if hpad > h or wpad > wd:
        xp = F.pad(x, (0, wpad - wd, 0, hpad - h))
    else:
        xp = x
    xp = xp.contiguous()

    st = xp.stride()
    view = torch.as_strided(
        xp,
        (ty, tx, n, c, length, length),
        (tile * st[2], tile * st[3], st[0], st[1], st[2], st[3]),
    )
    tiles = view.reshape(count, n, c, length, length).contiguous()

    xf = fft.rfft2(tiles.double(), s=(length, length))          # count,n,c,L,H2
    # kernel transform per output-channel chunk keeps the temporary small
    wk = w.flip(-1, -2).contiguous()                             # o,c,kh,kw
    a = xf.permute(3, 4, 0, 1, 2).contiguous().reshape(length * half, count * n, c)
    yf = torch.empty((length * half, count * n, o),
                     dtype=torch.complex128, device=x.device)
    step = 16 if o > 32 else o
    for o0 in range(0, o, step):
        o1 = min(o0 + step, o)
        wf = fft.rfft2(wk[o0:o1].double(), s=(length, length), dim=(2, 3))
        b = wf.permute(2, 3, 1, 0).contiguous().reshape(length * half, c, o1 - o0)
        torch.bmm(a, b, out=yf[:, :, o0:o1])
    y = fft.irfft2(yf.view(length, half, count, n, o).permute(2, 3, 4, 0, 1),
                   s=(length, length))
    yv = y.view(ty, tx, n, o, length, length)
    keep = yv[:, :, :, :, off:off + tile, off:off + tile]
    merged = keep.permute(2, 3, 0, 4, 1, 5).reshape(n, o, ty * tile, tx * tile)
    return merged[:, :, :ho, :wo]


def custom_kernel(data):
    x, w, _out = data
    if (
        x.dim() == 4
        and w.dim() == 4
        and x.is_cuda
        and x.shape[1] == w.shape[1]
        and w.shape[2] == w.shape[3]
        and x.shape[2] >= w.shape[2]
        and x.shape[3] >= w.shape[3]
    ):
        try:
            return _conv_fft_tiled(x.contiguous(), w.contiguous())
        except Exception:
            pass
    return F.conv2d(x.double(), w.double(), stride=1, padding=0).float()


if __name__ == "__main__":
    pass
