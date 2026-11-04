"""conv2d (valid, stride 1, no padding) via tiled FFT overlap-save.

The reference is a plain fp32 ``conv2d`` executed under deterministic backend
settings, which on the ranked shape falls back to a very slow algorithm.  This
implementation reformulates the operator as a sum of pointwise products in the
frequency domain:

  * the (H, W) input is cut into overlapping tiles of size (Th, Tw) with a
    stride of (T_h, T_w); every tile is zero-extended to the FFT box
    (Fh, Fw) >= (Th, Tw),
  * each tile is transformed once with a real 2-D FFT,
  * the kernel is transformed once per call (fresh weights every repeat),
  * for every frequency bin the channel mixing is one batched matrix product
    ``(Cin x (tiles*batch))`` times ``(Cin x Cout)``,
  * the inverse real FFT of each tile yields its valid output block, and the
    blocks are written back into the caller's output tensor.

Only fp32/complex64 arithmetic is used; no process-global backend state is
touched.
"""

import math

import torch
import torch.nn.functional as F

try:
    from task import input_t, output_t
except Exception:  # pragma: no cover - task module always present in eval
    input_t = object
    output_t = object


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

_SMOOTH = (2, 3, 5, 7)
_SMOOTH_TABLE = None


def _smooth_table(limit):
    global _SMOOTH_TABLE
    if _SMOOTH_TABLE is None:
        vals = [1]
        for p in _SMOOTH:
            grown = []
            for v in vals:
                x = v
                while x * p <= limit:
                    x *= p
                    grown.append(x)
            vals = sorted(set(vals + grown))
        _SMOOTH_TABLE = vals
    return _SMOOTH_TABLE


def _next_smooth(n, limit=None):
    """Smallest 2/3/5/7-smooth integer >= n (n is small here)."""
    if n <= 1:
        return 1
    table = _smooth_table(max(4096, n * 2 if limit is None else limit))
    for v in table:
        if v >= n:
            return v
    return n


def _plan_axis(out_len, kernel, tile_pref):
    """Return (tile, fft_len, n_tiles) for one spatial axis."""
    tile = max(1, min(int(tile_pref), out_len))
    ntile = (out_len + tile - 1) // tile
    block = tile + kernel - 1
    fft_len = _next_smooth(block)
    return tile, fft_len, ntile, block


# ---------------------------------------------------------------------------
# exact small-shape path: im2col + fp32 matmul (bit-safe, no FFT round-off)
# ---------------------------------------------------------------------------


def _im2col_conv(x, w):
    B, Cin, H, W = x.shape
    Cout, _, KH, KW = w.shape
    Ho = H - KH + 1
    Wo = W - KW + 1
    cols = F.unfold(x, (KH, KW))                    # (B, Cin*KH*KW, Ho*Wo)
    flat = w.reshape(Cout, Cin * KH * KW)
    out = torch.matmul(flat, cols)                  # (B, Cout, Ho*Wo)
    return out.reshape(B, Cout, Ho, Wo)


# ---------------------------------------------------------------------------
# FFT overlap-save path
# ---------------------------------------------------------------------------


def _fft_conv(x, w, th, tw):
    B, Cin, H, W = x.shape
    Cout, _, KH, KW = w.shape
    Ho = H - KH + 1
    Wo = W - KW + 1

    t_h, fh, nti, bh = _plan_axis(Ho, KH, th)
    t_w, fw, ntj, bw = _plan_axis(Wo, KW, tw)
    nf = fh * (fw // 2 + 1)
    ntl = nti * ntj

    need_h = nti * t_h + KH - 1
    need_w = ntj * t_w + KW - 1
    pad_h = need_h - H
    pad_w = need_w - W
    if pad_h > 0 or pad_w > 0:
        xp = F.pad(x, (0, max(0, pad_w), 0, max(0, pad_h)))
    else:
        xp = x[:, :, :need_h, :need_w]
    xp = xp.contiguous()

    stride_b = Cin * need_h * need_w
    stride_c = need_h * need_w
    blocks = xp.as_strided(
        (B, Cin, nti, ntj, bh, bw),
        (stride_b, stride_c, t_h * need_w, t_w, need_w, 1),
    ).contiguous()
    blocks = blocks.permute(2, 3, 0, 1, 4, 5).reshape(ntl, B * Cin, bh, bw)

    xf = torch.fft.rfft2(blocks, s=(fh, fw))
    # (ntl, B*Cin, fh, fw/2+1) -> (nf, ntl*B, Cin) with a cheap flat view
    xcols = xf.view(ntl, B, Cin, nf).permute(3, 0, 1, 2).reshape(nf, ntl * B, Cin)
    xcols = xcols.contiguous()

    wf = torch.fft.rfft2(w, s=(fh, fw))
    wf = torch.conj(wf).permute(2, 3, 0, 1).reshape(nf, Cout, Cin)
    wft = wf.transpose(1, 2).contiguous()

    yf = torch.bmm(xcols, wft)                       # (nf, ntl*B, Cout)
    yt = yf.permute(1, 2, 0).reshape(ntl * B, Cout, fh, fw // 2 + 1)
    y = torch.fft.irfft2(yt, s=(fh, fw))

    keep = y[:, :, :t_h, :t_w]
    keep = keep.reshape(nti, ntj, B, Cout, t_h, t_w)
    full = keep.permute(2, 3, 0, 4, 1, 5).reshape(B, Cout, nti * t_h, ntj * t_w)
    return full[:, :, :Ho, :Wo].contiguous()


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def _pick_tile(S, K, C, B):
    """Heuristic tile edge for one axis (measured cost model)."""
    if K <= 2:
        return max(1, min(S, 32))
    if K <= 4:
        return max(1, min(S, 28))
    # a few tiles per axis keeps the kernel transform amortised while keeping
    # the FFT box small; measured optimum is near T ~ K for large kernels.
    return max(8, min(S - K + 1, K + 1))


def custom_kernel(data):
    x, w, out = data
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or x.dim() != 4
        or w.dim() != 4
        or w.dtype != torch.float32
        or w.shape[1] != x.shape[1]
        or w.shape[0] == 0
    ):
        ref = F.conv2d(x, w, stride=1, padding=0)
        out[...] = ref
        return out

    B, Cin, H, W = x.shape
    Cout, _, KH, KW = w.shape
    if H < KH or W < KW:
        ref = F.conv2d(x, w, stride=1, padding=0)
        out[...] = ref
        return out

    Ho = H - KH + 1
    Wo = W - KW + 1
    small = B * Cout * Ho * Wo <= 2_000_000 and Cin * KH * KW <= 8192
    try:
        if small:
            res = _im2col_conv(x, w)
        else:
            th = _pick_tile(Ho, KH, Cin, B)
            tw = _pick_tile(Wo, KW, Cin, B)
            res = _fft_conv(x, w, th, tw)
        out[...] = res
        return out
    except Exception:
        ref = _im2col_conv(x, w)
        out[...] = ref
        return out
