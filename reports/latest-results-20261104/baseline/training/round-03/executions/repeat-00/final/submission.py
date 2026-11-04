"""FFT overlap-save valid convolution: strided tile views, fp32 transforms, fp64 contraction."""
import torch
import torch.nn.functional as F

_PLAN = {}
_TSET = (32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 160, 192, 256)


def _grid(L, BS):
    return max(1, -(-L // BS))


def _rect(x, w, Th, Tw, c128=True):
    b, cin, H, W = x.shape
    cout, _, K, Kh = w.shape
    Lh = H - K + 1
    Lw = W - Kh + 1
    BSh = Th - K + 1
    BSw = Tw - Kh + 1
    nbh = _grid(Lh, BSh)
    nbw = _grid(Lw, BSw)
    nt = nbh * nbw
    nb = b * nt
    T2 = Tw // 2 + 1
    Fq = Th * T2
    dev = x.device

    ph = (nbh - 1) * BSh + Th - H
    pw = (nbw - 1) * BSw + Tw - W
    xp = x
    if ph > 0 or pw > 0:
        xp = F.pad(x, (0, max(pw, 0), 0, max(ph, 0)))
    Hp, Wp = xp.shape[2], xp.shape[3]
    xv = xp.as_strided((b, cin, nbh, nbw, Th, Tw),
                       (cin * Hp * Wp, Hp * Wp, BSh * Wp, BSw, Wp, 1))
    xt = xv.contiguous().reshape(b * cin * nt, Th, Tw)

    Xf = torch.fft.rfft2(xt, dim=(-2, -1))
    del xt
    Xf = Xf.reshape(b * cin * nt, Fq)

    wf = torch.flip(w, dims=(-1, -2)).reshape(cout * cin, K, Kh)
    Wc = torch.fft.rfft2(wf, s=(Th, Tw), dim=(-2, -1))
    del wf
    Wview = Wc.reshape(cout, cin, Th, T2).permute(2, 3, 0, 1).reshape(Fq, cout, cin)
    Xb = Xf.reshape(b, cin, nt, Fq).permute(3, 1, 0, 2).reshape(Fq, cin, nb)
    if c128:
        Wf = torch.empty((Fq, cout, cin), device=dev, dtype=torch.complex128)
        Wf.copy_(Wview)
        X64 = torch.empty((Fq, cin, nb), device=dev, dtype=torch.complex128)
        X64.copy_(Xb)
        Xb = X64
    else:
        Wf = Wview.contiguous()
    del Wc, Wview
    Y = torch.bmm(Wf, Xb)
    del Xb, Wf, Xf

    ybuf = torch.empty((b * nt, cout, Th, T2), device=dev, dtype=torch.complex64)
    ybuf.copy_(Y.permute(2, 1, 0).view(b * nt, cout, Th, T2))
    del Y
    y = ybuf.view(b * nt * cout, Th, T2)
    y = torch.fft.irfft2(y, s=(Th, Tw), dim=(-2, -1))
    y = y.reshape(b, nbh, nbw, cout, Th, Tw)
    y = y[:, :, :, :, K - 1:K - 1 + BSh, Kh - 1:Kh - 1 + BSw]
    y = y.permute(0, 3, 1, 4, 2, 5).reshape(b, cout, nbh * BSh, nbw * BSw)
    return y[:, :, :Lh, :Lw]


def _time_rect(x, w, Th, Tw, reps=1):
    ev0 = torch.cuda.Event(True)
    ev1 = torch.cuda.Event(True)
    y = _rect(x, w, Th, Tw)
    torch.cuda.synchronize()
    del y
    best = None
    for _ in range(reps):
        ev0.record()
        y = _rect(x, w, Th, Tw)
        ev1.record()
        torch.cuda.synchronize()
        dt = ev0.elapsed_time(ev1)
        del y
        best = dt if best is None else min(best, dt)
    return best


def _plan(x, w):
    b, cin, H, W = x.shape
    cout, _, K, Kh = w.shape
    key = (b, cin, cout, H, W, K, Kh)
    got = _PLAN.get(key)
    if got is not None:
        return got
    free = torch.cuda.mem_get_info()[0]
    Lh = H - K + 1
    Lw = W - Kh + 1
    model = []
    for Th in _TSET:
        for Tw in _TSET:
            if Th < K + 1 or Tw < Kh + 1:
                continue
            nb = _grid(Lh, Th - K + 1) * _grid(Lw, Tw - Kh + 1)
            Fq = Th * (Tw // 2 + 1)
            need = 16 * Fq * (cin * b * nb + cout * cin) + 8 * cout * nb * Th * Tw
            if need > 0.3 * free:
                continue
            model.append((Fq * (nb * cin + 2.5 * cin * cout), Th, Tw))
    model.sort()
    # first pass: one timed call each on a model-ranked shortlist
    scored = []
    for _, Th, Tw in model[:24]:
        try:
            scored.append((_time_rect(x, w, Th, Tw, 1), Th, Tw))
        except Exception:
            torch.cuda.empty_cache()
    if not scored:
        raise RuntimeError('no feasible tile')
    scored.sort()
    # second pass: retime the leaders to avoid picking on measurement noise
    final = []
    for _, Th, Tw in scored[:4]:
        try:
            final.append((_time_rect(x, w, Th, Tw, 2), Th, Tw))
        except Exception:
            torch.cuda.empty_cache()
    if final:
        scored = final
    scored.sort()
    _PLAN[key] = (scored[0][1], scored[0][2])
    return _PLAN[key]


def custom_kernel(data):
    x, w, out = data
    if x.dim() != 4 or w.dim() != 4:
        return F.conv2d(x, w, stride=1, padding=0)
    b, cin, H, W = x.shape
    cout, cinw, K, Kh = w.shape
    if cinw != cin or H < K or W < Kh or K < 1 or Kh < 1:
        return F.conv2d(x, w, stride=1, padding=0)
    if x.dtype != torch.float32 or w.dtype != torch.float32 or not x.is_cuda:
        return F.conv2d(x, w, stride=1, padding=0)
    try:
        Th, Tw = _plan(x, w)
        y = _rect(x, w, Th, Tw)
    except Exception:
        return F.conv2d(x, w, stride=1, padding=0)
    out[...] = y
    return out
