import torch


def _good_fft_size(n):
    """Smallest 2/3/5-smooth integer >= n (cuFFT is fast on these)."""
    if n <= 1:
        return 1
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p3 = p5
        while p3 < best:
            p2 = p3
            while p2 < n:
                p2 *= 2
            if p2 < best:
                best = p2
            p3 *= 3
        p5 *= 5
    return best


def _conv_fft(x, w, out):
    B, C, H, W = x.shape
    O, _, kh, kw = w.shape
    oh = H - kh + 1
    ow = W - kw + 1

    k = max(kh, kw)
    S = _good_fft_size(2 * k - 1)
    to = S - k + 1
    ty = -(-oh // to)
    tx = -(-ow // to)
    Hp = (ty - 1) * to + S
    Wp = (tx - 1) * to + S
    Fq = S // 2 + 1
    Q = S * Fq

    dev = x.device
    if not x.is_contiguous():
        x = x.contiguous()
    xp = torch.zeros(B, C, Hp, Wp, device=dev, dtype=torch.float32)
    xp[:, :, :H, :W] = x

    ii = (-torch.arange(kh, device=dev)) % S
    jj = (-torch.arange(kw, device=dev)) % S
    wpad = torch.zeros(O, C, S, S, device=dev, dtype=torch.float32)
    wpad[:, :, ii[:, None], jj[None, :]] = w
    Wf = torch.fft.rfft2(wpad)                       # (O, C, S, Fq)

    sx = xp.stride()
    patches = xp.as_strided(
        (B, C, ty, tx, S, S), (sx[0], sx[1], to * sx[2], to * sx[3], sx[2], sx[3])
    )
    T = ty * tx
    X = torch.fft.rfft2(patches.reshape(B, C, T, S, S))   # (B, C, T, S, Fq)

    Xq = X.permute(3, 4, 1, 0, 2).reshape(Q, C, B * T).contiguous()
    Wq = Wf.permute(2, 3, 0, 1).reshape(Q, O, C).contiguous()
    Y = torch.empty(Q, O, B * T, device=dev, dtype=Xq.dtype)
    qb = 1024
    for q0 in range(0, Q, qb):
        q1 = min(Q, q0 + qb)
        torch.bmm(Wq[q0:q1], Xq[q0:q1], out=Y[q0:q1])
    del Xq, X
    Y = Y.reshape(S, Fq, O, B, T).permute(3, 2, 4, 0, 1)   # (B, O, T, S, Fq)
    y = torch.fft.irfft2(Y.reshape(B * O * T, S, Fq), s=(S, S))
    y = y.reshape(B, O, ty, tx, S, S)
    yg = y[:, :, :, :, :to, :to].permute(0, 1, 2, 4, 3, 5)
    yg = yg.reshape(B, O, ty * to, tx * to)
    out[...] = yg[:, :, :oh, :ow]
    return out


def custom_kernel(data):
    x, w, out = data
    return _conv_fft(x, w, out)
