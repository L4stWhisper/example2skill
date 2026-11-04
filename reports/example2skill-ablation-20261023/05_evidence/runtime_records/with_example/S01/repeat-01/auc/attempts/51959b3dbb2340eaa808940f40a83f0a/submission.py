"""2D convolution (valid, no padding, stride 1) for the conv2d_v2 task.

Fast path: overlap-save FFT convolution with the channel contraction done as a
single batched matrix multiply over frequency bins.  Everything else falls back
to torch.nn.functional.conv2d so any unanticipated shape stays correct.
"""
import torch
import torch.nn.functional as F

from task import input_t, output_t

_FFT_CACHE = {}


def _next_fast(n: int) -> int:
    """Smallest 2^a*3^b*5^c that is >= n."""
    best = 1 << 30
    p2 = 1
    while p2 < 2 * n:
        p3 = p2
        while p3 < 2 * n:
            p5 = p3
            while p5 < 2 * n:
                if p5 >= n and p5 < best:
                    best = p5
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best


def _plan(B, C, Co, S, K, dev):
    key = (B, C, Co, S, K, str(dev))
    pl = _FFT_CACHE.get(key)
    if pl is not None:
        return pl
    T = _next_fast(max(2 * K, K + 32))
    Tv = T - K + 1
    O = S - K + 1
    nb = (O + Tv - 1) // Tv
    Sp = (nb - 1) * Tv + T
    pl = (T, Tv, O, nb, Sp)
    _FFT_CACHE[key] = pl
    return pl


def _fft_conv(x, w, pl):
    B, C, S, _ = x.shape
    Co, Cin, K, _ = w.shape
    T, Tv, O, nb, Sp = pl
    Fh = T // 2 + 1
    Fb = T * Fh
    xp = x.new_zeros((B, C, Sp, Sp))
    xp[:, :, :S, :S] = x
    wf = w.new_zeros((Co, C, T, T))
    wf[:, :, :K, :K] = w.flip(2, 3)
    Wf = torch.fft.rfft2(wf)
    st = xp.stride()
    blk = xp.as_strided((B, C, nb, nb, T, T),
                        (st[0], st[1], Tv * st[2], Tv * st[3], st[2], st[3]))
    blk = blk.permute(0, 2, 3, 1, 4, 5).contiguous().view(B * nb * nb, C, T, T)
    Xf = torch.fft.rfft2(blk)
    M = B * nb * nb
    X3 = Xf.permute(2, 3, 0, 1).reshape(Fb, M, C)
    W3 = Wf.permute(2, 3, 1, 0).reshape(Fb, C, Co)
    Y = torch.bmm(X3, W3)
    Y = Y.view(T, Fh, M, Co).permute(2, 3, 0, 1).contiguous()
    y = torch.fft.irfft2(Y, s=(T, T))
    y = y[:, :, K - 1:, K - 1:]
    out = x.new_empty((B, Co, nb * Tv, nb * Tv))
    out.view(B, Co, nb, Tv, nb, Tv)[...] = y.view(B, nb, nb, Co, Tv, Tv).permute(0, 3, 1, 4, 2, 5)
    return out[:, :, :O, :O].contiguous()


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
    if S != S2 or K != K2 or Cin != C:
        return False
    if K < 8 or S < 64 or K > S:
        return False
    if Co > 512 or C > 512:
        return False
    return True


def custom_kernel(data: input_t) -> output_t:
    input_tensor, kernel, output = data
    if _eligible(input_tensor, kernel):
        try:
            return _fft_conv(input_tensor, kernel,
                            _plan(input_tensor.shape[0], input_tensor.shape[1],
                                  kernel.shape[0], input_tensor.shape[2],
                                  kernel.shape[2], input_tensor.device))
        except Exception:
            pass
    output[...] = F.conv2d(input_tensor, kernel, stride=1, padding=0)
    return output
