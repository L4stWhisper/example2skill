"""Frequency-domain implementation of the valid 2-D convolution.

The operator is a linear map (valid cross-correlation of a (B, C, H, W) input
with a (C, C, K, K) kernel), so it is evaluated in the Fourier domain.  The
padded input is cut into overlapping Th x Tw tiles whose valid region is
(Th-K+1) x (Tw-K+1), each tile is transformed with a real 2-D FFT, the spectra
are contracted against the (once per call) transformed kernel, and the products
are mapped back with the inverse real transform.  Multiplication by the
conjugate of the zero-padded kernel spectrum realises the correlation, and the
transform sizes are chosen so every wraparound lands in the discarded border of
its tile.
"""

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _gather_kernel(x, out, C, H, W, TH, TW, VH, VW, NW, P, RH: tl.constexpr, RW: tl.constexpr):
        pid = tl.program_id(0)
        pid_bc = tl.program_id(1)
        i = pid // NW
        j = pid - i * NW
        c = pid_bc % C
        b = pid_bc // C
        r = tl.arange(0, RH)
        s = tl.arange(0, RW)
        ih = i * VH + r
        iw = j * VW + s
        m = (r[:, None] < TH) & (s[None, :] < TW) & (ih[:, None] < H) & (iw[None, :] < W)
        v = tl.load(x + ((b * C + c) * H + ih[:, None]) * W + iw[None, :], mask=m, other=0.0)
        st = (r[:, None] < TH) & (s[None, :] < TW)
        tl.store(out + ((pid_bc * P + pid) * TH + r[:, None]) * TW + s[None, :], v, mask=st)

    @triton.jit
    def _scatter_kernel(y, out, C, TH, TW, VH, VW, NH, NW, P, OH, OW, RH: tl.constexpr, RW: tl.constexpr):
        pid = tl.program_id(0)
        pid_bc = tl.program_id(1)
        i = pid // NW
        j = pid - i * NW
        c = pid_bc % C
        b = pid_bc // C
        r = tl.arange(0, RH)
        s = tl.arange(0, RW)
        oh = i * VH + r
        ow = j * VW + s
        lm = (r[:, None] < VH) & (s[None, :] < VW)
        v = tl.load(y + ((pid_bc * P + pid) * TH) * TW + r[:, None] * TW + s[None, :], mask=lm, other=0.0)
        m = lm & (oh[:, None] < OH) & (ow[None, :] < OW)
        tl.store(out + ((b * C + c) * OH + oh[:, None]) * OW + ow[None, :], v, mask=m)

    @triton.jit
    def _transpose_kernel(src, dst, R, C, BR: tl.constexpr, BC: tl.constexpr):
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        r = pid_r * BR + tl.arange(0, BR)
        c = pid_c * BC + tl.arange(0, BC)
        m = (r[:, None] < R) & (c[None, :] < C)
        v = tl.load(src + r[:, None] * C + c[None, :], mask=m)
        tl.store(dst + c[None, :] * R + r[:, None], v, mask=m)

    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False


def _gather_tiles(x, out, th, tw, vh, vw, nh, nw, b, c):
    h, w = x.shape[2], x.shape[3]
    p = nh * nw
    if _HAVE_TRITON and th <= 128 and tw <= 128:
        rh = 1 << (th - 1).bit_length()
        rw = 1 << (tw - 1).bit_length()
        _gather_kernel[(p, b * c)](x, out, c, h, w, th, tw, vh, vw, nw, p,
                                   RH=rh, RW=rw, num_warps=4)
    else:
        xp = x.new_zeros((b, c, (nh - 1) * vh + th, (nw - 1) * vw + tw))
        xp[:, :, :h, :w].copy_(x)
        out.copy_(xp.unfold(2, th, vh).unfold(3, tw, vw).reshape(b * c * p, th, tw))


def _scatter_tiles(y, out, th, tw, vh, vw, nh, nw, b, c, ho, wo):
    oh = nh * vh
    ow = nw * vw
    p = nh * nw
    if _HAVE_TRITON and th <= 128 and tw <= 128:
        rh = 1 << (vh - 1).bit_length()
        rw = 1 << (vw - 1).bit_length()
        _scatter_kernel[(p, b * c)](y.view(b * c * p, th, tw), out, c, th, tw, vh, vw,
                                    nh, nw, p, ho, wo, RH=rh, RW=rw, num_warps=4)
    else:
        yv = y.view(b, c, nh, nw, th, tw)[:, :, :, :, :vh, :vw]
        canvas = yv.permute(0, 1, 2, 4, 3, 5).reshape(b, c, oh, ow)
        out.copy_(canvas[:, :, :ho, :wo])


def _transpose_into(a, out):
    """out = a.T for 2-D tensors (tiled, device side, exact)."""
    R, C = a.shape
    if _HAVE_TRITON and R >= 32 and C >= 32:
        _transpose_kernel[(triton.cdiv(R, 32), triton.cdiv(C, 32))](
            a.view(torch.int64), out.view(torch.int64), R, C, BR=32, BC=32,
            num_warps=8,
        )
    else:
        out.copy_(a.t())
    return out


_PLANS = {}


def _tile_candidates(k, h, w):
    """Feasible tile geometries, ordered by a cheap op-count model."""
    ho = h - k + 1
    wo = w - k + 1
    out = []
    for th in (32, 40, 48, 56, 64, 72, 80, 88, 96, 112, 128):
        if th < k:
            continue
        for tw in (32, 40, 48, 56, 64, 72, 80, 88, 96, 112, 128):
            if tw < k:
                continue
            vh = th - k + 1
            vw = tw - k + 1
            nh = (ho + vh - 1) // vh
            nw = (wo + vw - 1) // vw
            p = nh * nw
            f = th * (tw // 2 + 1)
            cost = f * p * 1.0 + p * th * tw * 0.6 + th * tw * 3.0
            out.append((cost, th, tw))
    out.sort()
    return [(th, tw) for _, th, tw in out]


def _make_buffers(x, w, th, tw):
    b, c, h, wd = x.shape
    k = w.shape[2]
    ho = h - k + 1
    wo = wd - k + 1
    vh = th - k + 1
    vw = tw - k + 1
    nh = (ho + vh - 1) // vh
    nw = (wo + vw - 1) // vw
    p = nh * nw
    n = b * c * p
    f1 = tw // 2 + 1
    f = th * f1
    lh = (nh - 1) * vh + th
    lw = (nw - 1) * vw + tw
    bufs = {
        'xp': x.new_zeros((b, c, lh, lw)),
        'wp': w.new_zeros((c, c, th, tw)),
        'tiles': x.new_empty((n, th, tw)),
        'xt': torch.empty((b, f, c, p), dtype=torch.complex64, device=x.device),
        'wt': torch.empty((f, c * c), dtype=torch.complex64, device=x.device),
        'yt': torch.empty((n, th, f1), dtype=torch.complex64, device=x.device),
    }
    plan = (th, tw, nh, nw, p, n, f1, f, ho, wo, vh, vw)
    return bufs, plan


def _run(x, w, out, bufs, plan):
    th, tw, nh, nw, p, n, f1, f, ho, wo, vh, vw = plan
    b, c, h, wd = x.shape
    k = w.shape[2]
    xp = bufs['xp']
    wp = bufs['wp']
    wp[:, :, :k, :k].copy_(w)
    tiles = bufs['tiles']
    _gather_tiles(x, tiles, th, tw, vh, vw, nh, nw, b, c)
    fx = torch.fft.rfft2(tiles)
    xt = bufs['xt']
    if b == 1:
        _transpose_into(fx.view(p * c, f), xt.view(f, p * c))
    else:
        xt.copy_(fx.view(b, c, p, th, f1).permute(0, 3, 4, 1, 2).reshape(b, f, c, p))
    fw = torch.fft.rfft2(wp)
    wt = bufs['wt']
    _transpose_into(fw.view(c * c, f), wt)
    wf = wt.view(f, c, c).conj()
    yf = torch.matmul(wf, xt)
    yt = bufs['yt']
    if b == 1:
        _transpose_into(yf.view(f, p * c), yt.view(p * c, f))
    else:
        yt.copy_(yf.view(b, th, f1, c, p).permute(0, 3, 4, 1, 2).reshape(n, th, f1))
    yv = torch.fft.irfft2(yt, s=(th, tw))
    _scatter_tiles(yv, out, th, tw, vh, vw, nh, nw, b, c, ho, wo)
    return out


def _im2col(x, w, out):
    """Exact fp32 fallback that touches no process-global backend state."""
    b, c, h, wd = x.shape
    k = w.shape[2]
    ho = h - k + 1
    wo = wd - k + 1
    wm = w.reshape(c, c * k * k)
    strip = max(1, int((1 << 22) // max(1, c * k * k * wo)))
    for y0 in range(0, ho, strip):
        y1 = min(ho, y0 + strip)
        cols = x[:, :, y0:y1 + k - 1, :].unfold(2, k, 1).unfold(3, k, 1)
        cols = cols.reshape(b, c, y1 - y0, wo, k * k)
        cols = cols.permute(0, 1, 4, 2, 3).reshape(b, c * k * k, (y1 - y0) * wo)
        res = torch.matmul(wm, cols)
        out[:, :, y0:y1, :] = res.view(b, c, y1 - y0, wo)
    return out


def _time_ms(fn, reps=2):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    best = float('inf')
    for _ in range(reps):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end))
    return best


def custom_kernel(data):
    x, w, out = data
    ok = (
        x.is_cuda
        and x.dtype == torch.float32
        and x.dim() == 4
        and w.dim() == 4
        and w.shape[0] == x.shape[1]
        and w.shape[1] == x.shape[1]
        and w.shape[2] == w.shape[3]
    )
    if not ok:
        return _im2col(x, w, out) if x.is_cuda else out

    b, c, h, wd = x.shape
    k = w.shape[2]
    if h < k or wd < k or c == 0 or b == 0:
        return out

    key = (b, c, h, wd, k)
    entry = _PLANS.get(key)
    if entry is None:
        try:
            screened = []
            for th, tw in _tile_candidates(k, h, wd):
                bufs = None
                try:
                    bufs, plan = _make_buffers(x, w, th, tw)
                    if plan[5] > 40000:
                        continue
                    _run(x, w, out, bufs, plan)
                    ms = _time_ms(lambda: _run(x, w, out, bufs, plan), reps=1)
                    screened.append((ms, th, tw))
                except Exception:
                    continue
                finally:
                    bufs = None
            screened.sort()
            best = None
            for ms, th, tw in screened[:3]:
                bufs, plan = _make_buffers(x, w, th, tw)
                _run(x, w, out, bufs, plan)
                ms2 = _time_ms(lambda: _run(x, w, out, bufs, plan), reps=2)
                if best is None or ms2 < best[0]:
                    best = (ms2, bufs, plan)
                    bufs = None
            if best is None:
                return _im2col(x, w, out)
            entry = (best[1], best[2])
            _PLANS[key] = entry
        except Exception:
            return _im2col(x, w, out)

    bufs, plan = entry
    try:
        return _run(x, w, out, bufs, plan)
    except Exception:
        _PLANS.pop(key, None)
        return _im2col(x, w, out)
