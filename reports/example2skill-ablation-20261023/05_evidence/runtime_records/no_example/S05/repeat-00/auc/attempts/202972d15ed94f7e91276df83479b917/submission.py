import torch
import torch.nn.functional as F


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

    dev = x.device
    xp = torch.zeros(B, C, Hp, Wp, device=dev, dtype=torch.float32)
    xp[:, :, :H, :W] = x

    ii = (-torch.arange(kh, device=dev)) % S
    jj = (-torch.arange(kw, device=dev)) % S
    wpad = torch.zeros(O, C, S, S, device=dev, dtype=torch.float32)
    wpad[:, :, ii[:, None], jj[None, :]] = w
    Wf = torch.fft.rfft2(wpad).reshape(O, C, S * (S // 2 + 1))

    sx = xp.stride()
    patches = xp.as_strided(
        (B, C, ty, tx, S, S), (sx[0], sx[1], to * sx[2], to * sx[3], sx[2], sx[3])
    )
    T = ty * tx
    X = torch.fft.rfft2(patches.reshape(B, C, T, S, S))
    X = X.reshape(B, C, T, S * (S // 2 + 1))
    Y = torch.einsum("bctq,ocq->botq", X, Wf)
    Y = Y.reshape(B * O * T, S, S // 2 + 1)
    y = torch.fft.irfft2(Y, s=(S, S)).reshape(B, O, ty, tx, S, S)

    full = torch.zeros(B, O, ty * to, tx * to, device=dev, dtype=torch.float32)
    for i in range(ty):
        for j in range(tx):
            full[:, :, i * to:(i + 1) * to, j * to:(j + 1) * to] = (
                y[:, :, i, j, :to, :to]
            )
    out[...] = full[:, :, :oh, :ow]
    return out


def custom_kernel(data):
    x, w, out = data
    return _conv_fft(x, w, out)
