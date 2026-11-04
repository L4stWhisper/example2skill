"""2D convolution (valid, stride 1, no padding) - FFT overlap-save fast path."""
import torch
import torch.nn.functional as F

from task import input_t, output_t

# The reference oracle runs with TF32 disabled and deterministic cuDNN.  Match
# that numerics mode once at import so every path (including fallbacks) is
# accurate fp32.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

_PLANS = {}


def _next_fast(n):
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


def _plan(B, C, Co, S, K):
    key = (B, C, Co, S, K)
    pl = _PLANS.get(key)
    if pl is None:
        T = _next_fast(max(2 * K, K + 24))
        Tv = T - K + 1
        O = S - K + 1
        nb = (O + Tv - 1) // Tv
        Sp = (nb - 1) * Tv + T
        pl = (T, Tv, O, nb, Sp)
        _PLANS[key] = pl
    return pl


def _fft_conv(x, w, pl, dt):
    B, C, S, _ = x.shape
    Co, Cin, K, _ = w.shape
    T, Tv, O, nb, Sp = pl
    Fh = T // 2 + 1
    Fb = T * Fh
    xp = x.new_zeros((B, C, Sp, Sp))
    xp[:, :, :S, :S] = x
    wf = w.new_zeros((Co, C, T, T))
    wf[:, :, :K, :K] = w.flip(2, 3)
    Wf = torch.fft.rfft2(wf.to(dt))
    W3 = Wf.permute(2, 3, 1, 0).reshape(Fb, C, Co)
    st = xp.stride()
    blk = xp.as_strided((B, C, nb, nb, T, T),
                        (st[0], st[1], Tv * st[2], Tv * st[3], st[2], st[3]))
    blk = blk.permute(0, 2, 3, 1, 4, 5).contiguous().view(B * nb * nb, C, T, T)
    M = B * nb * nb
    Xf = torch.fft.rfft2(blk.to(dt))
    X3 = Xf.permute(2, 3, 0, 1).reshape(Fb, M, C)
    Y = torch.bmm(X3, W3)
    Y = Y.view(T, Fh, M, Co).permute(2, 3, 0, 1).contiguous()
    y = torch.fft.irfft2(Y, s=(T, T)).to(torch.float32)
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
    if S != S2 or K != K2 or Cin != C or Co != C:
        return False
    if K < 8 or S < 64 or K > S or C > 256:
        return False
    return True


def custom_kernel(data: input_t) -> output_t:
    input_tensor, kernel, output = data
    if _eligible(input_tensor, kernel):
        try:
            B, C, S, _ = input_tensor.shape
            K = kernel.shape[2]
            pl = _plan(B, C, kernel.shape[0], S, K)
            return _fft_conv(input_tensor, kernel, pl, torch.complex64)
        except Exception:
            pass
    output[...] = F.conv2d(input_tensor, kernel, stride=1, padding=0)
    return output
