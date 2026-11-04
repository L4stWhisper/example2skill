"""2D convolution (valid, stride 1, no padding) for the conv2d_v2 contract.

Fast path: overlap-save FFT convolution.  The channel contraction is a single
batched complex matmul over all (block, frequency) pairs, tensors are kept in
channels-last order so the real FFTs see the transform axes as contiguous
inner axes, and the block unfold is a zero-copy as_strided view of one padded
copy of the input.  Everything outside the guarded regime falls back to
F.conv2d, which is also the exact reference computation.

The reference oracle evaluates with TF32 disabled; the fp32 flag is pinned at
import so every path of this module matches that numerics mode.
"""
import torch
import torch.nn.functional as F

from task import input_t, output_t

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

_PLANS = {}


def _next_fast(n, mult=2):
    """Smallest 2^a*3^b*5^c >= n (optionally scaled by mult)."""
    best = 1 << 30
    lim = mult * n
    p2 = 1
    while p2 < lim:
        p3 = p2
        while p3 < lim:
            p5 = p3
            while p5 < lim:
                if p5 >= n and p5 < best:
                    best = p5
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best


def _plan(B, C, Co, S, K):
    key = (B, C, Co, S, K)
    pl = _PLANS.get(key)
    if pl is not None:
        return pl
    T = _next_fast(2 * K - 1)
    Tv = T - K + 1
    O = S - K + 1
    nb = (O + Tv - 1) // Tv
    Sp = (nb - 1) * Tv + T
    pl = (T, Tv, O, nb, Sp)
    _PLANS[key] = pl
    return pl


def _fft_conv(x, w, pl):
    B, C, S, _ = x.shape
    Co, Cin, K, _ = w.shape
    T, Tv, O, nb, Sp = pl
    Fh = T // 2 + 1
    Fb = T * Fh

    # one padded channels-last copy of the input
    xp = x.new_zeros((B, Sp, Sp, C))
    xp[:, :S, :S, :] = x.permute(0, 2, 3, 1)

    # padded, spatially flipped kernel -> spectrum  (T, Fh, C, Co)
    wf = w.new_zeros((T, T, C, Co))
    wf[:K, :K, :, :] = w.permute(2, 3, 1, 0).flip(0, 1)
    Wf = torch.fft.rfft2(wf, dim=(0, 1)).reshape(Fb, C, Co)

    # zero-copy overlapping blocks  (B, nb, nb, T, T, C)
    st = xp.stride()
    blk = xp.as_strided((B, nb, nb, T, T, C),
                        (st[0], Tv * st[1], Tv * st[2], st[1], st[2], st[3]))
    Xf = torch.fft.rfft2(blk, dim=(3, 4))
    M = B * nb * nb
    X2 = Xf.reshape(M, Fb, C).transpose(0, 1)
    Y = torch.bmm(X2, Wf).transpose(0, 1).reshape(B, nb, nb, T, Fh, Co)
    y = torch.fft.irfft2(Y, s=(T, T), dim=(3, 4))

    out = x.new_empty((B, O, O, Co))
    v = y[:, :, :, K - 1:K - 1 + Tv, K - 1:K - 1 + Tv, :]
    v = v.permute(0, 1, 3, 2, 4, 5).reshape(B, nb * Tv, nb * Tv, Co)
    out[:, :O, :O, :] = v[:, :O, :O, :]
    return out


def _eligible(x, w):
    if x.dim() != 4 or w.dim() != 4:
        return False
    if x.device.type != "cuda" or w.device.type != "cuda":
        return False
    if x.dtype != torch.float32 or w.dtype != torch.float32:
        return False
    if not (x.is_contiguous() and w.is_contiguous()):
        return False
    B, C, S, S2 = x.shape
    Co, Cin, K, K2 = w.shape
    if S != S2 or K != K2 or Cin != C or Co != C:
        return False
    if K < 8 or S < 64 or K > S or C > 512 or B > 8:
        return False
    return True


def custom_kernel(data: input_t) -> output_t:
    x, w, output = data
    if _eligible(x, w):
        try:
            B, C, S, _ = x.shape
            return _fft_conv(x, w, _plan(B, C, w.shape[0], S, w.shape[2])) \
                .permute(0, 3, 1, 2).contiguous()
        except Exception:
            pass
    output[...] = F.conv2d(x, w, stride=1, padding=0)
    return output
