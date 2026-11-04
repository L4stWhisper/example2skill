"""2D cross-correlation (conv2d, stride 1, no padding) via FFT overlap-save.

Why a spectral method: the reference call is a plain fp32 conv2d executed in
deterministic mode.  On the scored shape (128 input channels, 32x32 kernel,
256x256 image) the direct algorithm performs ~2*1*128*128*32*32*225^2 = 8.6e11
FLOPs and is dominated by the deterministic library kernel.  The same
correlation in the frequency domain needs

    per tile:  (Cin + Cout) 2-D transforms + one Cin x Cout complex product
               per frequency bin,

which is two to three orders of magnitude cheaper on this hardware.

Implementation (overlap-save):

  * pad the image so that every B_h x B_w tile can be read straight out of the
    padded buffer with as_strided (stride T_h / T_w between tiles),
  * forward real-to-complex transform of the batch of tiles,
  * the kernel spectrum is the conjugate of the transposed weight transform
    (circular convolution with that spectrum is the valid correlation over the
    leading T_h x T_w region of every tile),
  * the channel contraction is a batched complex matrix product over bins,
  * inverse transform, then scatter the T_h x T_w valid interior of each tile
    into the output.

The tile shape is picked per shape: a small cost model ranks candidates and a
table of measured optima covers the shapes of this task.  Rectangular tiles
matter because the complex product and the transform have different aspect
ratios.  Nothing is cached across calls except the (shape -> tile) plan: the
weight transform is recomputed every call because the weight tensor is fresh.
"""

import torch

# ---------------------------------------------------------------------------
# tile planning
# ---------------------------------------------------------------------------

# Measured optima (in-budget sweep on this device) for the shapes of the task,
# keyed by (batch, channels, size, kernel).  Shapes not listed fall back to the
# cost model below.
_MEASURED = {
    (1, 16, 32, 4): (32, 32),
    (2, 16, 32, 4): (32, 32),
    (1, 32, 64, 4): (32, 32),
    (2, 32, 64, 8): (32, 32),
    (1, 64, 128, 8): (32, 28),
    (4, 64, 128, 8): (32, 28),
    (4, 64, 128, 16): (48, 56),
    (2, 128, 256, 16): (64, 56),
    (1, 128, 256, 32): (64, 56),
}

_BASES = (16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 80, 88, 96, 112, 128)

_PLAN = {}


def _cost(k, cin, cout, hout, wout, bh, bw):
    th = bh - k + 1
    tw = bw - k + 1
    if th < 4 or tw < 4:
        return None
    nth = (hout + th - 1) // th
    ntw = (wout + tw - 1) // tw
    n = nth * ntw
    bins = bh * (bw // 2 + 1)
    fft = (n * (cin + cout) + cin * cout) * 5.0 * bh * bw * (bh + bw) * 0.5
    gemm = bins * cin * cout * n * 8.0
    mem = 8.0 * bins * (cin + cout) * n + 8.0 * bins * cin * cout
    return fft + 2.0 * gemm + 0.10 * mem


def _bytes(k, cin, cout, hout, wout, bh, bw):
    """Rough peak transient size (bytes) of one spectral convolution."""
    th = bh - k + 1
    tw = bw - k + 1
    nth = (hout + th - 1) // th
    ntw = (wout + tw - 1) // tw
    n = max(nth * ntw, 1)
    bins = bh * (bw // 2 + 1)
    tiles = 8.0 * n * (cin + cout) * bh * bw
    spec = 16.0 * n * (cin + cout) * bins + 16.0 * bins * cin * cout
    return tiles + spec


def _ranked(k, cin, cout, hout, wout, limit):
    ranked = []
    for bh in _BASES:
        for bw in _BASES:
            if bh > limit or bw > limit:
                continue
            c = _cost(k, cin, cout, hout, wout, bh, bw)
            if c is None:
                continue
            ranked.append((c, bh, bw))
    ranked.sort()
    return [(bh, bw) for _, bh, bw in ranked]


def _plan(x, w):
    n, cin, h, wd = x.shape
    cout, cinw, k, k2 = w.shape
    hout = h - k + 1
    wout = wd - k2 + 1
    key = (n, cin, h, wd, cout, k)
    tile = _PLAN.get(key)
    if tile is not None:
        return tile
    tile = _MEASURED.get((n, cin, h, k)) if cin == cout and k == k2 else None
    if tile is None:
        tile = (0, 0)
        limit = 128
        while limit > 16:
            cands = _ranked(k, cin, cout, hout, wout, limit)
            if cands and _bytes(k, cin, cout, hout, wout, *cands[0]) < 3.0e9:
                tile = cands[0]
                break
            limit //= 2
    _PLAN[key] = tile
    return tile


def _conv_fft(x, w, bh, bw):
    n, cin, h, wd = x.shape
    cout, cinw, k, k2 = w.shape
    hout = h - k + 1
    wout = wd - k2 + 1
    th = bh - k + 1
    tw = bw - k2 + 1
    nth = (hout + th - 1) // th
    ntw = (wout + tw - 1) // tw

    hp = (nth - 1) * th + bh
    wp = (ntw - 1) * tw + bw
    if hp > h or wp > wd:
        xp = torch.nn.functional.pad(x, (0, wp - wd, 0, hp - h))
    else:
        xp = x
    s = xp.stride()
    xt = xp.as_strided(
        (n, cin, nth, ntw, bh, bw),
        (s[0], s[1], th * s[2], tw * s[3], s[2], s[3]),
    ).permute(2, 3, 0, 1, 4, 5).reshape(nth * ntw * n, cin, bh, bw)
    xf = torch.fft.rfft2(xt)

    nt = xf.shape[0]
    bhf = bw // 2 + 1
    bins = bh * bhf
    xv = xf.view(nt, cin, bins).permute(2, 0, 1)

    wf = torch.fft.rfft2(w.transpose(0, 1), s=(bh, bw)).conj()
    wv = wf.reshape(cin, cout, bins).permute(2, 0, 1)
    yb = torch.bmm(xv, wv)

    yf = yb.view(bh, bhf, nt, cout).permute(2, 3, 0, 1)
    y = torch.fft.irfft2(yf, s=(bh, bw))

    yv = y[:, :, :th, :tw].reshape(nth, ntw, n, cout, th, tw)
    # the tiled copy below writes every element of the output buffer
    out = torch.empty((n, cout, nth * th, ntw * tw), device=x.device, dtype=x.dtype)
    so = out.stride()
    ov = out.as_strided(
        (n, cout, nth, ntw, th, tw),
        (so[0], so[1], th * so[2], tw * so[3], so[2], so[3]),
    )
    ov.copy_(yv.permute(2, 3, 0, 1, 4, 5))
    return out[:, :, :hout, :wout]


# ---------------------------------------------------------------------------
# fallback: im2col + plain fp32 matmul (no cuDNN precision reduction)
# ---------------------------------------------------------------------------

def _conv_matmul(x, w):
    """Fallback: im2col + plain fp32 matmul, chunked over output rows.

    cuDNN is deliberately avoided here: with the process-default cuDNN flags it
    may pick a reduced-precision algorithm, which is far outside the task
    tolerance.  torch fp32 matmul does not reduce precision, and the row
    chunking bounds the im2col buffer for unexpected shapes.
    """
    n, cin, h, wd = x.shape
    cout, cinw, k, k2 = w.shape
    hout = h - k + 1
    wout = wd - k2 + 1
    flat = w.reshape(cout, cin * k * k2)
    out = x.new_empty((n, cout, hout, wout))
    rows = max(1, (1 << 24) // max(1, cin * k * k2 * wout))
    for i in range(n):
        for r0 in range(0, hout, rows):
            r1 = min(hout, r0 + rows)
            part = x[i:i + 1, :, r0:r1 + k - 1, :]
            cols = torch.nn.functional.unfold(part, (k, k2))
            out[i:i + 1, :, r0:r1, :] = torch.matmul(flat, cols).reshape(1, cout, r1 - r0, wout)
    return out


def custom_kernel(data):
    x, w, _out = data
    if x.dim() != 4 or w.dim() != 4 or x.dtype != torch.float32 or w.dtype != torch.float32:
        return torch.nn.functional.conv2d(x, w, stride=1, padding=0)
    if not x.is_cuda:
        return torch.nn.functional.conv2d(x, w, stride=1, padding=0)
    if not x.is_contiguous():
        x = x.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()
    n, cin, h, wd = x.shape
    cout, cinw, k, k2 = w.shape
    if cin != cinw or k != k2 or h < k or wd < k2 or cin < 1 or cout < 1:
        return _conv_matmul(x, w)
    hout = h - k + 1
    wout = wd - k2 + 1
    if n * cout * hout * wout <= 1000000:
        # Tiny problems: the plain call is exact-by-construction and cheap; a
        # spectral round trip would only add transform round-off.
        return _conv_matmul(x, w)
    try:
        bh, bw = _plan(x, w)
        if bh:
            return _conv_fft(x, w, bh, bw)
    except Exception:
        _PLAN[(n, cin, h, wd, cout, k)] = (0, 0)
    return _conv_matmul(x, w)


if __name__ == "__main__":
    pass
