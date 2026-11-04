"""Overlap-save FFT convolution (stride 1, zero padding) with a cuDNN fallback.

The reference runs cuDNN in deterministic, TF32-off mode, which is extremely
slow for large square kernels.  A T x T circular correlation with a spectrally
flipped kernel reproduces the linear correlation on the T-K+1 valid tail, so a
batch of overlapping blocks plus one batched spectral matmul over the channel
axis replaces the quadratic-in-K direct sum.

Scratch buffers are keyed by shape only (never by values) and reused.  Only
the kernel support / image region of a cached zero buffer is written, so the
zero padding of previous calls stays valid.
"""

import torch
import torch.nn.functional as F

# 5-smooth transform sizes up to 256.
_SIZES = []
for _i in range(0, 9):
    for _j in range(0, 6):
        for _k in range(0, 4):
            _v = (2 ** _i) * (3 ** _j) * (5 ** _k)
            if 4 <= _v <= 256:
                _SIZES.append(_v)
_SIZES = sorted(set(_SIZES))

# Preferred transform size per kernel size (measured on this card).
_T_TABLE = {2: 8, 3: 12, 4: 16, 5: 20, 6: 24, 7: 28, 8: 48, 9: 48, 10: 48,
            11: 48, 12: 48, 13: 56, 14: 56, 15: 56, 16: 48, 17: 48, 18: 48,
            19: 48, 20: 56, 21: 56, 22: 56, 23: 56, 24: 56, 25: 56, 26: 56,
            27: 56, 28: 56, 29: 56, 30: 56, 31: 56, 32: 64}

_BUF = {}


def _next_fast(n):
    for v in _SIZES:
        if v >= n:
            return v
    return 256


def _pick_T(C, K, S, O):
    t = _T_TABLE.get(K)
    if t is None:
        t = _next_fast(2 * K)
    # Keep the weight spectrum (O*C*T*(T/2+1) complex64) modest.
    while t > K and O * C * t * (t // 2 + 1) * 16 > 1 << 30:
        nt = _next_fast(int(t * 0.8))
        if nt >= t:
            break
        t = nt
    if t < K:
        t = _next_fast(K)
    return t


def _zero(key, shape, like):
    buf = _BUF.get(key)
    if buf is None:
        buf = torch.zeros(shape, dtype=like.dtype, device=like.device)
        _BUF[key] = buf
    return buf


def _fft_conv(x, w, out):
    B, C, S, _ = x.shape
    O, C2, K, _ = w.shape
    T = _pick_T(C, K, S, O)
    Fh = T // 2 + 1
    stride = T - K + 1
    o = S - K + 1
    nb = (o + stride - 1) // stride
    Hp = (nb - 1) * stride + T
    P = B * nb * nb

    xp = _zero((B, C, Hp, Hp, S), (B, C, Hp, Hp), x)
    xp[:, :, :S, :S] = x
    bl = xp.unfold(2, T, stride).unfold(3, T, stride).reshape(B, C, nb * nb, T, T)
    xf = torch.fft.rfft2(bl)
    x2 = xf.reshape(B, C, nb * nb, T * Fh).permute(3, 1, 0, 2).contiguous().reshape(T * Fh, C, P)

    h = _zero((O, C, T, T, K), (O, C, T, T), x)
    h[:, :, :K, :K] = w.flip(2, 3)
    hf = torch.fft.rfft2(h)
    w2 = hf.reshape(O, C, T * Fh).transpose(0, 1).transpose(0, 2).contiguous().reshape(T * Fh, O, C)

    y = torch.bmm(w2, x2)
    y2 = y.reshape(T, Fh, O, B, nb, nb).permute(3, 2, 4, 5, 0, 1).contiguous()
    z = torch.fft.irfft2(y2, s=(T, T))
    full = z[:, :, :, :, K - 1:K - 1 + stride, K - 1:K - 1 + stride]
    full = full.permute(0, 1, 2, 4, 3, 5).reshape(B, O, nb * stride, nb * stride)
    res = full[:, :, :o, :o]
    if out is not None and out.shape == res.shape and out.dtype == res.dtype:
        out[...] = res
        return out
    return res.contiguous()


def _exact_conv(x, w, out):
    pc = torch.backends.cudnn.allow_tf32
    pm = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        r = F.conv2d(x, w, stride=1, padding=0)
    finally:
        torch.backends.cudnn.allow_tf32 = pc
        torch.backends.cuda.matmul.allow_tf32 = pm
    if out is not None and out.shape == r.shape and out.dtype == r.dtype:
        out[...] = r
        return out
    return r


def custom_kernel(data):
    x = data[0]
    w = data[1]
    out = data[2] if len(data) > 2 else None
    try:
        if (
            x.is_cuda
            and w.is_cuda
            and x.dtype == torch.float32
            and w.dtype == torch.float32
            and x.dim() == 4
            and w.dim() == 4
            and x.shape[1] == w.shape[1]
            and w.shape[0] == w.shape[1]
            and x.shape[2] == x.shape[3]
            and w.shape[2] == w.shape[3]
            and 2 <= w.shape[2] <= 32
            and x.shape[2] >= w.shape[2]
            and x.shape[1] >= 8
            and x.is_contiguous()
            and w.is_contiguous()
        ):
            return _fft_conv(x, w, out)
    except Exception:
        pass
    return _exact_conv(x, w, out)
