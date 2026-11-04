"""Overlap-save FFT convolution (stride 1, zero padding) with a plain cuDNN fallback.

The reference runs cuDNN in deterministic, TF32-off mode, which is extremely slow
for large square kernels.  Cross-correlation over a T x T circular block with a
spectrally flipped kernel reproduces the linear correlation on the T-K+1 valid
tail, so a batch of overlapped blocks plus one batched spectral matmul over the
channel axis replaces the quadratic-in-K direct sum.
"""

import torch
import torch.nn.functional as F

# 5-smooth candidate transform sizes.
_SIZES = []
_a = 1
for _i in range(0, 9):
    for _j in range(0, 6):
        for _k in range(0, 4):
            _v = (2 ** _i) * (3 ** _j) * (5 ** _k)
            if 4 <= _v <= 256:
                _SIZES.append(_v)
_SIZES = sorted(set(_SIZES))

# Per-kernel-size transform choice (measured on the ranked shape family).
_T_TABLE = {2: 8, 3: 12, 4: 16, 5: 20, 6: 24, 7: 28, 8: 32, 9: 36, 10: 40, 11: 44,
            12: 48, 13: 52, 14: 56, 15: 60, 16: 64, 17: 64, 18: 64, 19: 64, 20: 64,
            21: 64, 22: 64, 23: 64, 24: 64, 25: 64, 26: 64, 27: 64, 28: 64, 29: 64,
            30: 64, 31: 64, 32: 64}


def _next_fast(n):
    for v in _SIZES:
        if v >= n:
            return v
    return 256


def _pick_T(C, K, S, O):
    """Transform size: enough valid tail per block, cheap weight spectrum."""
    t = _T_TABLE.get(K)
    if t is None:
        t = _next_fast(4 * K)
    # keep the weight spectrum (C*C*T*(T/2+1) complex64) below ~3 GB
    while t > K and O * C * t * (t // 2 + 1) * 16 > 3 * 1024 * 1024 * 1024:
        t = _next_fast(int(t * 0.8))
        if t < K:
            t = _next_fast(K)
            break
    if t < K:
        t = _next_fast(K)
    return t


def _fft_conv(x, w, out):
    B, C, S, _ = x.shape
    K = w.shape[2]
    O = w.shape[0]
    T = _pick_T(C, K, S, O)
    Fh = T // 2 + 1
    stride = T - K + 1
    o = S - K + 1
    nb = (o + stride - 1) // stride
    Hp = (nb - 1) * stride + T
    P = B * nb * nb

    xp = x.new_zeros((B, C, Hp, Hp))
    xp[:, :, :S, :S] = x
    bl = xp.unfold(2, T, stride).unfold(3, T, stride).reshape(B, C, nb * nb, T, T)
    xf = torch.fft.rfft2(bl)
    x2 = xf.permute(3, 4, 1, 0, 2).reshape(T * Fh, C, P).contiguous()

    h = x.new_zeros((O, C, T, T))
    h[:, :, :K, :K] = w.flip(2, 3)
    hf = torch.fft.rfft2(h)
    w2 = hf.permute(2, 3, 0, 1).reshape(T * Fh, O, C).contiguous()

    y = torch.bmm(w2, x2)
    y2 = y.reshape(T, Fh, O, B, nb, nb).permute(3, 2, 4, 5, 0, 1).contiguous()
    z = torch.fft.irfft2(y2, s=(T, T))  # B,O,nb,nb,T,T

    tail = z[:, :, :, :, K - 1:, K - 1:]
    full = tail.permute(0, 1, 2, 4, 3, 5).reshape(B, O, nb * stride, nb * stride)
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
    x, w, out = data[0], data[1], (data[2] if len(data) > 2 else None)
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
