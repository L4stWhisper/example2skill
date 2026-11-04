"""Conv2D (valid, stride 1) via overlap-save FFT convolution in fp32.

The reference is cuDNN fp32 non-TF32. Direct fp32 conv needs C*K*K = 131072
MACs per output element (~1.7 TFLOP at the ranked shape), which is far above
what A100 fp32 can do in a few ms. In the frequency domain the channel
contraction needs only C*C MACs per frequency bin, i.e. ~1000x fewer
arithmetic ops; the remaining cost is cuFFT transforms plus one batched GEMM.
"""
import torch

_BUF = {}
_SIZE = {}


def _fast(n):
    """smallest 2/3/5-smooth size >= n (cuFFT friendly)."""
    best = _SIZE.get(n)
    if best is not None:
        return best
    best = None
    for a in range(1, 13):
        p2 = 2 ** a
        for b in range(0, 8):
            p23 = p2 * 3 ** b
            if p23 > n * 4:
                break
            for c in range(0, 5):
                v = p23 * 5 ** c
                if v >= n and (best is None or v < best):
                    best = v
    _SIZE[n] = best
    return best


def _buf(key, shape, device):
    t = _BUF.get(key)
    if t is None or t.shape != shape or t.device != device:
        t = torch.zeros(shape, device=device, dtype=torch.float32)
        _BUF[key] = t
    return t


def _pick_m(k):
    m = 2 * k
    while m - k + 1 < 16:
        m += 8
    return _fast(m)


def _fft_conv(x, w):
    b, ci, s, _ = x.shape
    co, ci2, k, _ = w.shape
    oh = s - k + 1
    dev = x.device
    m = _pick_m(k)
    v = m - k + 1
    nb = (oh + v - 1) // v
    p = (nb - 1) * v + m
    fb = m // 2 + 1
    ftot = m * fb

    xp = _buf(('x', b, ci, p), (b, ci, p, p), dev)
    xp[..., :s, :s] = x
    blk = xp.unfold(2, m, v).unfold(3, m, v).reshape(b, ci, nb * nb, m, m).contiguous()
    xr = torch.fft.rfft2(blk, dim=(-2, -1))
    del blk

    kp = _buf(('k', co, ci2, m), (co, ci2, m, m), dev)
    kp[:, :, :k, :k] = torch.flip(w, dims=(-1, -2))
    wr = torch.fft.rfft2(kp, dim=(-2, -1))

    wf = wr.permute(2, 3, 0, 1).reshape(1, ftot, co, ci2)
    xf = xr.permute(0, 2, 3, 4, 1).reshape(b, nb * nb, ftot, ci).permute(0, 2, 3, 1)
    del xr
    y = torch.matmul(wf, xf)
    del xf
    y = y.reshape(b, m, fb, co, nb * nb).permute(0, 3, 4, 1, 2).reshape(
        b * co * nb * nb, m, fb)
    y = torch.fft.irfft2(y, s=(m, m), dim=(-2, -1))
    y = y.reshape(b, co, nb, nb, m, m)[..., k - 1:k - 1 + v, k - 1:k - 1 + v]
    y = y.permute(0, 1, 2, 4, 3, 5).reshape(b, co, nb * v, nb * v)
    return y[..., :oh, :oh].contiguous()


def custom_kernel(data):
    x, w, out = data
    if x.dtype == torch.float32 and x.dim() == 4 and w.shape[2] >= 2 and w.shape[2] % 2 == 0:
        y = _fft_conv(x, w)
        out[...] = y
        return out
    prev = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.nn.functional.conv2d(x, w, out=out)
    finally:
        torch.backends.cudnn.allow_tf32 = prev
    return out
