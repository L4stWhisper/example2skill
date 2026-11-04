"""Overlap-save FFT conv v7 (production candidate)."""
import torch
import torch.fft as _fft
import triton
import triton.language as tl

_TILE = (33, 25)
BLOCK = 2048
TBLOCK = 16


@triton.jit
def _pad(w, dst, Ci, KH, KW, TH, TW, BLOCK: tl.constexpr):
    """dst (Co*Ci, TH, TW) zero-padded kernel; one program per row segment."""
    row = tl.program_id(0)
    seg = tl.program_id(1)
    idx = seg * BLOCK + tl.arange(0, BLOCK)
    m = idx < TH * TW
    h = idx // TW
    c = idx % TW
    mm = m & (h < KH) & (c < KW)
    v = tl.load(w + row.to(tl.int64) * (KH * KW) + h * KW + c, mask=mm, other=0.0)
    tl.store(dst + row.to(tl.int64) * (TH * TW) + idx, v, mask=m)


@triton.jit
def _t2(src, dst, R, C, LD, CONJ: tl.constexpr, BLOCK: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    r = pr * BLOCK + tl.arange(0, BLOCK)
    c = pc * BLOCK + tl.arange(0, BLOCK)
    m = (r[:, None] < R) & (c[None, :] < C)
    v = tl.load(src + r[:, None] * LD + c[None, :], mask=m, other=0)
    if CONJ:
        v = v ^ -9223372036854775808
    vt = tl.trans(v)
    mt = (c[:, None] < C) & (r[None, :] < R)
    tl.store(dst + c[:, None] * R + r[None, :], vt, mask=mt)


def t2(src, R, C, LD, conj=False):
    out = torch.empty((C, R), dtype=torch.int64, device=src.device)
    g = (triton.cdiv(R, TBLOCK), triton.cdiv(C, TBLOCK))
    _t2[g](src, out, R, C, LD, CONJ=conj, BLOCK=TBLOCK)
    return out


@triton.jit
def _gather(xs, dst, C, H, W, NT, ti, tj, TH, TW, oh, ow, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    seg = tl.program_id(1)
    n = row % NT
    c = row // NT
    b = n // (ti * tj)
    i = (n // tj) % ti
    j = n % tj
    idx = seg * BLOCK + tl.arange(0, BLOCK)
    m = idx < TH * TW
    th = idx // TW
    tw = idx % TW
    h = i * oh + th
    w = j * ow + tw
    m2 = m & (h < H) & (w < W)
    v = tl.load(xs + (b * C + c) * (H * W) + h * W + w, mask=m2, other=0.0)
    tl.store(dst + row.to(tl.int64) * (TH * TW) + idx, v, mask=m)


@triton.jit
def _scatter(src, dst, Co, NT, ti, tj, TH, TW, oh, ow, OH, OW, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    seg = tl.program_id(1)
    n = row % NT
    co = row // NT
    b = n // (ti * tj)
    i = (n // tj) % ti
    j = n % tj
    idx = seg * BLOCK + tl.arange(0, BLOCK)
    a = idx // ow
    w = idx % ow
    m = idx < oh * ow
    h = i * oh + a
    v = tl.load(src + row.to(tl.int64) * (TH * TW) + a * TW + w, mask=m, other=0.0)
    m = m & (h < OH) & (j * ow + w < OW)
    tl.store(dst + (b * Co + co) * (OH * OW) + h.to(tl.int64) * OW + (j * ow + w), v, mask=m)


def info_of(x, w, oh, ow):
    B, C, H, W = x.shape
    Co, Ci, KH, KW = w.shape
    OH = H - KH + 1
    OW = W - KW + 1
    TH = oh + KH - 1
    TW = ow + KW - 1
    ti = (OH + oh - 1) // oh
    tj = (OW + ow - 1) // ow
    nt = B * ti * tj
    nf = TW // 2 + 1
    return dict(B=B, C=C, H=H, W=W, Co=Co, Ci=Ci, KH=KH, KW=KW, OH=OH, OW=OW,
                TH=TH, TW=TW, ti=ti, tj=tj, nt=nt, nf=nf, F=TH * nf, oh=oh, ow=ow)


def forward(x, w, out, d):
    B, C, H, W = d['B'], d['C'], d['H'], d['W']
    Co, Ci, KH, KW = d['Co'], d['Ci'], d['KH'], d['KW']
    OH, OW, TH, TW = d['OH'], d['OW'], d['TH'], d['TW']
    ti, tj, nt, nf, F = d['ti'], d['tj'], d['nt'], d['nf'], d['F']
    oh, ow = d['oh'], d['ow']
    dev = x.device
    nrow = Co * Ci

    segs = triton.cdiv(TH * TW, BLOCK)
    wp = torch.zeros((nrow, TH, TW), dtype=torch.float32, device=dev)
    wp.view(Co, Ci, TH, TW)[:, :, :KH, :KW].copy_(w)
    wf = _fft.rfft2(wp)
    wt = t2(wf.view(torch.int64).reshape(nrow, F), nrow, F, F, conj=True)
    wc = wt.view(torch.complex64).view(F, Co, Ci)

    xg = torch.empty((C * nt, TH, TW), dtype=torch.float32, device=dev)
    _gather[(C * nt, triton.cdiv(TH * TW, BLOCK))](
        x, xg, C, H, W, nt, ti, tj, TH, TW, oh, ow, BLOCK=BLOCK)
    xf = _fft.rfft2(xg)
    xi = t2(xf.view(torch.int64).reshape(C * nt, F), C * nt, F, F)
    xc = xi.view(torch.complex64).view(F, C, nt)

    yf = torch.bmm(wc, xc)
    yi = t2(yf.view(torch.int64).reshape(F, Co * nt), F, Co * nt, Co * nt)
    yv = _fft.irfft2(yi.view(torch.complex64).view(Co * nt, TH, nf), s=(TH, TW))

    _scatter[(Co * nt, triton.cdiv(oh * ow, BLOCK))](
        yv.view(Co * nt, TH * TW), out, Co, nt, ti, tj, TH, TW, oh, ow, OH, OW, BLOCK=BLOCK)
    return out


_TILE = (33, 25)
_PLAN = {}
_TSCREEN = [(39, 47), (33, 25), (49, 41), (25, 33), (29, 31), (33, 31),
            (57, 33), (49, 49), (41, 49), (25, 21), (41, 31), (33, 33),
            (29, 21), (25, 25), (33, 59), (57, 31), (41, 50), (29, 59)]
_SCREEN_MIN_OUT = 3_000_000


def _screen(x, w, out, OH, OW):
    dev = x.device
    best = None
    for oh, ow in _TSCREEN:
        oh2, ow2 = min(oh, OH), min(ow, OW)
        try:
            d = info_of(x, w, oh2, ow2)
            for _ in range(2):
                forward(x, w, out, d)
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                forward(x, w, out, d)
                e.record()
                torch.cuda.synchronize()
                ts.append(s.elapsed_time(e))
            ts.sort()
            med = ts[len(ts) // 2]
            if best is None or med < best[0]:
                best = (med, oh2, ow2)
        except Exception:
            continue
    return (best[1], best[2]) if best else (33, 25)


def _fallback(x, w, out):
    """Exact fp32 im2col contraction for unsupported shapes (never uses library dispatch)."""
    import torch.nn.functional as _F
    cols = _F.unfold(x, kernel_size=(w.shape[2], w.shape[3]))
    res = w.reshape(w.shape[0], -1) @ cols
    out.copy_(res.view(w.shape[0], x.shape[0], out.shape[2], out.shape[3]).permute(1, 0, 2, 3))
    return out


def _fits(d):
    """Reject plans whose scratch would be excessive (> ~2.5 GiB of fp32 tiles)."""
    per_tile = d['TH'] * d['TW']
    scratch = 4 * (d['C'] * d['nt'] * per_tile + d['Co'] * d['nt'] * per_tile
                   + d['F'] * (d['C'] + d['Co']) * d['nt'] * 8)
    return scratch < 2.5 * 1024 ** 3


def custom_kernel(data):
    x, w, out = data
    if (x.dim() != 4 or w.dim() != 4 or x.dtype != torch.float32 or w.dtype != torch.float32
            or not x.is_cuda or x.shape[1] != w.shape[1] or w.shape[0] != out.shape[1]):
        return _fallback(x, w, out)
    B, C, H, W = x.shape
    Co, Ci, KH, KW = w.shape
    OH = H - KH + 1
    OW = W - KW + 1
    if OH < 1 or OW < 1 or KH < 1 or KW < 1:
        return _fallback(x, w, out)
    key = (B, C, H, W, Co, KH, KW)
    tile = _PLAN.get(key)
    if tile is None:
        if B * Co * OH * OW >= _SCREEN_MIN_OUT:
            tile = _screen(x, w, out, OH, OW)
        else:
            tile = (33, 25)
        if not _fits(info_of(x, w, min(tile[0], OH), min(tile[1], OW))):
            tile = (17, 17)
        _PLAN[key] = tile
    oh, ow = tile
    d = info_of(x, w, min(oh, OH), min(ow, OW))
    if not _fits(d):
        return _fallback(x, w, out)
    try:
        return forward(x, w, out, d)
    except Exception:
        _PLAN.pop(key, None)
        return _fallback(x, w, out)
