import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _xpose(src, dst, M, P, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    m = (rm < M)[:, None] & (rn < P)[None, :]
    t = tl.load(src + rm[:, None] * P + rn[None, :], mask=m, other=0)
    tt = tl.trans(t)
    m2 = (rn < P)[:, None] & (rm < M)[None, :]
    tl.store(dst + rn[:, None] * M + rm[None, :], tt, mask=m2)


@triton.jit
def _xpose_cj(src, dst, M, P, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    m = (rm < M)[:, None] & (rn < P)[None, :]
    t = tl.load(src + rm[:, None] * P + rn[None, :], mask=m, other=0)
    t = t ^ -9223372036854775808
    tt = tl.trans(t)
    m2 = (rn < P)[:, None] & (rm < M)[None, :]
    tl.store(dst + rn[:, None] * M + rm[None, :], tt, mask=m2)


@triton.jit
def _tiles(x, dst, BI, BT, TH, TW, VH, VW, NH, NW, H, W, NEL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < NEL
    s = idx % NW
    t = idx // NW
    r = t % NH
    t2 = t // NH
    j = t2 % TW
    t3 = t2 // TW
    i = t3 % TH
    c = t3 // TH
    gr = i * VH + r
    gc = j * VW + s
    ok = m & (gr < H) & (gc < W)
    src = ((c * H + gr) * W + gc)
    v = tl.load(x + src, mask=ok, other=0.0)
    o = ((c * BT + BI * TH * TW + i * TW + j)) * (NH * NW) + r * NW + s
    tl.store(dst + o, v, mask=m)


@triton.jit
def _gather(y, out, HO, WO, VH, VW, NH, NW, TH, TW, CO, NEL,
            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < NEL
    wo = idx % WO
    t = idx // WO
    ho = t % HO
    t2 = t // HO
    c = t2 % CO
    b = t2 // CO
    i = ho // VH
    rr = ho - i * VH
    j = wo // VW
    ss = wo - j * VW
    src = ((((b * CO + c) * TH + i) * TW + j) * NH + rr) * NW + ss
    v = tl.load(y + src, mask=m, other=0.0)
    tl.store(out + idx, v, mask=m)


def _xpose_c(src, M, P, conj=False, BM=32, BN=128):
    isc = src.dtype == torch.complex64
    s = src.view(torch.int64) if isc else src
    dst = torch.empty((P, M), device=s.device, dtype=s.dtype)
    grid = (triton.cdiv(M, BM), triton.cdiv(P, BN))
    if conj:
        _xpose_cj[grid](s, dst, M, P, BM, BN, num_warps=4)
    else:
        _xpose[grid](s, dst, M, P, BM, BN, num_warps=4)
    return dst.view(torch.complex64) if isc else dst


_bufs = {}


def _buf(key, shape, like):
    b = _bufs.get(key)
    if b is None or b.shape != shape or b.device != like.device:
        b = like.new_zeros(shape)
        if len(_bufs) > 8:
            _bufs.clear()
        _bufs[key] = b
    return b


def _fft_conv(x, w, out, nh, nw):
    b, ci, h, wd = x.shape
    co, _, kh, kw = w.shape
    ho = h - kh + 1
    wo = wd - kw + 1
    vh = nh - kh + 1
    vw = nw - kw + 1
    th = (ho + vh - 1) // vh
    tw = (wo + vw - 1) // vw
    fw = nw // 2 + 1
    p = nh * fw
    t = th * tw
    nk = co * ci
    total = nk + b * ci * t
    buf = _buf(('f', total, nh, nw), (total, nh, nw), x)
    buf[:nk].view(co, ci, nh, nw)[..., :kh, :kw] = w
    n_tile = ci * t
    start = nk
    dst = buf[start:]
    for bi in range(b):
        _tiles[(triton.cdiv(n_tile * nh * nw, 1024),)](
            x[bi], dst, bi, b * t, th, tw, vh, vw, nh, nw, h, wd,
            ci * t * nh * nw, 1024)
    spec = torch.fft.rfft2(buf, dim=(-2, -1))
    kf = spec[:nk].view(co * ci, p)
    kr = _xpose_c(kf, nk, p, conj=True).view(p, co, ci)
    xs = spec[nk:].view(b * ci * t, p)
    xr = _xpose_c(xs, b * ci * t, p).view(p, ci, b * t)
    yf = torch.bmm(kr, xr)
    yt = _xpose_c(yf.reshape(p, co * b * t), p, co * b * t).view(co, b * t, nh, fw)
    yv = yt.view(co, b, th, tw, nh, fw).permute(1, 0, 2, 3, 4, 5)
    y = torch.fft.irfft2(yv, s=(nh, nw), dim=(-2, -1))
    nel = out.numel()
    _gather[(triton.cdiv(nel, 1024),)](y, out, ho, wo, vh, vw, nh, nw, th, tw, co, nel, 1024)
    return out


def _im2col_conv(x, w, out):
    b, ci, h, wd = x.shape
    co, _, kh, kw = w.shape
    ho = h - kh + 1
    wo = wd - kw + 1
    cols = F.unfold(x, (kh, kw))
    res = w.reshape(co, ci * kh * kw) @ cols
    out[...] = res.reshape(b, co, ho, wo)
    return out


def _edges_for(k):
    """Transform-edge grid: a coarse ladder just above the kernel size."""
    hi = min(2 * k + 34, 168)
    vals = list(range(k + 4, hi + 1, 4))
    if not vals:
        vals = [k + 4]
    return vals


def _candidates(size, k, b, ci, co):
    """All feasible transform edges, cheapest-model-first.

    The tuner screens this whole list with one timed call each, because cuFFT
    selects different kernels for neighbouring edges and an op-count model
    cannot rank them reliably (measured: an edge ranked 66th by the model was
    2.4% faster than its top pick).  The model only orders the screen.
    """
    ho = size - k + 1
    scored = []
    for nh in _edges_for(k):
        for nw in _edges_for(k):
            if nh < k + 1 or nw < k + 1:
                continue
            vh, vw = nh - k + 1, nw - k + 1
            th = (ho + vh - 1) // vh
            tw = (ho + vw - 1) // vw
            tiles = th * tw
            if tiles > 400:
                continue
            fw = nw // 2 + 1
            p = nh * fw
            pts = (4 * b * ci + 2 * co * ci + b * co) * tiles * nh * nw
            slots = 64 * ((b * tiles + 63) // 64)
            macs = p * slots * co * ci
            cost = pts * 0.16 + macs
            scored.append((cost, nh, nw))
    scored.sort()
    return [(nh, nw) for _, nh, nw in scored]


def _screen(size, k, b, ci, co, nh, nw, x, w, out):
    _fft_conv(x, w, out, nh, nw)
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    _fft_conv(x, w, out, nh, nw)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)


_plans = {}


def _plan_for(key, size, k, b, ci, co):
    plan = _plans.get(key)
    if plan is not None:
        return plan
    cands = _candidates(size, k, b, ci, co)
    if not cands:
        raise RuntimeError('no fft plan')
    n_elems = b * ci * size * size
    if 4 * (n_elems + co * ci * k * k) + 64 * 1024 * 1024 > 3 * 1024 ** 3:
        _plans[key] = cands[0]
        return cands[0]
    dev = torch.device('cuda')
    gen = torch.Generator(device=dev)
    gen.manual_seed(1234)
    x = torch.randn((b, ci, size, size), device=dev, dtype=torch.float32, generator=gen)
    w = torch.randn((co, ci, k, k), device=dev, dtype=torch.float32, generator=gen)
    out = torch.empty((b, co, size - k + 1, size - k + 1), device=dev, dtype=torch.float32)
    best = None
    best_t = None
    try:
        ranked = []
        for nh, nw in cands:
            try:
                t = _screen(size, k, b, ci, co, nh, nw, x, w, out)
            except Exception:
                continue
            ranked.append((t, nh, nw))
        ranked.sort()
        for t, nh, nw in ranked[:6]:
            lo = t
            for _ in range(2):
                try:
                    t2 = _screen(size, k, b, ci, co, nh, nw, x, w, out)
                except Exception:
                    t2 = lo
                if t2 < lo:
                    lo = t2
            if best_t is None or lo < best_t:
                best_t = lo
                best = (nh, nw)
    finally:
        del x, w, out
    if best is None:
        best = cands[0]
    _plans[key] = best
    return best


def custom_kernel(data):
    x, w, out = data
    if (not x.is_cuda or x.dtype != torch.float32 or x.dim() != 4
            or w.dim() != 4 or w.shape[1] != x.shape[1]):
        return _im2col_conv(x, w, out)
    b, ci, h, wd = x.shape
    co, _, kh, kw = w.shape
    ho = h - kh + 1
    wo = wd - kw + 1
    if kh < 2 or kw < 2 or kh > 96 or kw > 96 or ho <= 0 or wo <= 0:
        return _im2col_conv(x, w, out)
    if b * ci * ho * wo <= 1 << 15:
        return _im2col_conv(x, w, out)
    key = (b, ci, co, kh, kw, h, wd)
    try:
        nh, nw = _plan_for(key, h, max(kh, kw), b, ci, co)
        return _fft_conv(x, w, out, nh, nw)
    except Exception:
        return _im2col_conv(x, w, out)
