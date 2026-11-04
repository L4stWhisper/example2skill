"""FFT overlap-save conv, NCHW-native, per-shape block-size plan."""
import torch
import torch.nn.functional as F
from task import input_t, output_t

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


def _fft_conv(x, w, T):
    B, C, S, _ = x.shape
    Co, _, K, _ = w.shape
    Tv = T - K + 1
    O = S - K + 1
    nb = (O + Tv - 1) // Tv
    Sp = (nb - 1) * Tv + T
    Fh = T // 2 + 1
    Fb = T * Fh

    wk = w.permute(2, 3, 1, 0).flip(0, 1).contiguous()
    a = torch.fft.rfft(wk, n=T, dim=1)
    Wf = torch.fft.fft(a, n=T, dim=0).reshape(Fb, C, Co)

    xp = x.new_zeros((B, C, Sp, Sp))
    xp[:, :, :S, :S] = x
    st = xp.stride()
    blk = xp.as_strided((B, C, nb, nb, T, T),
                        (st[0], st[1], Tv * st[2], Tv * st[3], st[2], st[3]))
    blk = blk.permute(0, 2, 3, 1, 4, 5).reshape(B * nb * nb, C, T, T)
    Xf = torch.fft.rfft2(blk, dim=(2, 3))
    M = B * nb * nb
    X2 = Xf.permute(2, 3, 0, 1).reshape(Fb, M, C)
    Y = torch.bmm(X2, Wf).reshape(T, Fh, M, Co).permute(2, 3, 0, 1).contiguous()
    y = torch.fft.irfft2(Y, s=(T, T), dim=(2, 3))
    out = x.new_empty((B, Co, nb * Tv, nb * Tv))
    v = y[:, :, K - 1:K - 1 + Tv, K - 1:K - 1 + Tv]
    v = v.reshape(B, nb, nb, Co, Tv, Tv).permute(0, 3, 1, 4, 2, 5)
    out[...] = v.reshape(B, Co, nb * Tv, nb * Tv)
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
    if K < 8 or S < 64 or K > S or C > 512 or B > 8:
        return False
    return True


_PROFILE = ((8, 64, 128), (16, 64, 128), (16, 128, 256), (32, 128, 256))


def _pick_T(B, C, S, K):
    for (k, c, s), t in zip(_PROFILE, (25, 45, 49, 63)):
        if K == k and C == c and S == s:
            return t
    T = _next_fast(2 * K - 1)
    while T - K + 1 < 16:
        T += 2
    return T


def custom_kernel(data: input_t) -> output_t:
    x, w, output = data
    if _eligible(x, w):
        try:
            B, C, S, _ = x.shape
            K = w.shape[2]
            return _fft_conv(x, w, _pick_T(B, C, S, K))
        except Exception:
            pass
    output[...] = F.conv2d(x, w, stride=1, padding=0)
    return output
