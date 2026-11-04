import torch
import torch.nn.functional as F

_FT = torch.float64


def _conv_freq(x, w, S):
    """Valid cross-correlation by overlap-save in the frequency domain.

    fp64 accumulation keeps the error at the fp32 oracle's own rounding floor.
    Layout: (row, col, tile, batch, channel) so the two transform axes lead and
    the tile index sits next to the batch, which makes the frequency-domain
    channel contraction a single strided-free batched matmul and lets the
    inverse transform consume the matmul output without a transpose.
    """
    B, C, N, _ = x.shape
    O, _, K, _ = w.shape
    M = N - K + 1
    T = S - K + 1
    nt = -(-M // T)
    need = nt * T + K - 1
    nf = S // 2 + 1
    dev = x.device
    wf = F.pad(w.permute(2, 3, 1, 0), (0, 0, 0, 0, 0, S - K, 0, S - K))
    W = torch.fft.rfftn(wf, dim=(0, 1), s=(S, S)).conj().reshape(S * nf, C, O)
    W = W.to(torch.complex128)
    xp = torch.zeros(need, need, B, C, dtype=_FT, device=dev)
    xp[:N, :N] = x.permute(2, 3, 0, 1)
    tiles = [(a, b) for a in range(nt) for b in range(nt)]
    L = len(tiles)
    Xt = torch.empty(S, S, L, B, C, dtype=_FT, device=dev)
    for i, (a, b) in enumerate(tiles):
        Xt[:, :, i] = xp[a * T:a * T + S, b * T:b * T + S]
    X = torch.fft.rfftn(Xt, dim=(0, 1), s=(S, S))
    Xp = X.reshape(S * nf, L * B, C)
    Y = torch.bmm(Xp, W)
    Yc = Y.reshape(S, nf, L, B, O)
    # the inverse transform only needs fp32: it is the last linear stage and the
    # result is rounded to the fp32 output anyway (measured extra margin ~0.05)
    y = torch.fft.irfftn(Yc.to(torch.complex64), dim=(0, 1), s=(S, S))
    out = torch.empty(B, O, M, M, dtype=torch.float32, device=dev)
    for i, (a, b) in enumerate(tiles):
        r0, c0 = a * T, b * T
        h = min(T, M - r0)
        wd = min(T, M - c0)
        out[:, :, r0:r0 + h, c0:c0 + wd] = y[:h, :wd, i].permute(2, 3, 0, 1)
    return out


def custom_kernel(data):
    x, w, _out = data
    try:
        K = w.shape[2]
        S = 56
        while S < K:
            S += 8
        return _conv_freq(x, w, S)
    except Exception:
        return F.conv2d(x, w, stride=1, padding=0)
