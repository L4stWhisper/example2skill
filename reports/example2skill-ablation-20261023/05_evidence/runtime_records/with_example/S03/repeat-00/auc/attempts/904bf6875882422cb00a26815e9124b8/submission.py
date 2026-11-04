"""Overlap-save FFT Conv2D (stride 1, no padding), channel-major layout."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

_SCR = {}


def _pick_T(K):
    # smallest fast transform with T >= 2K-1 (overlap-save valid region K-1..T)
    T = 32
    while T < 2 * K:
        T *= 2
    return T


def _buf(key, shape, device):
    b = _SCR.get(key)
    if b is None or tuple(b.shape) != tuple(shape) or b.device != device:
        b = torch.zeros(shape, dtype=torch.float32, device=device)
        _SCR[key] = b
    return b


def _fft_conv(x, w, T):
    B, Cin, S, _ = x.shape
    Cout, Cin2, Kh, Kw = w.shape
    K = Kh
    So = S - K + 1
    step = T - K + 1
    nb = (So + step - 1) // step
    H = max(S, (nb - 1) * step + T)
    F = T // 2 + 1
    N = B * nb * nb
    dev = x.device

    h = _buf(("h", Cout, Cin, K, T, str(dev)), (Cout, Cin, T, T), dev)
    h[:, :, :K, :K] = w.flip(2, 3)

    xp = _buf(("x", B, Cin, S, H, T, str(dev)), (B, Cin, H, H), dev)
    xp[:, :, :S, :S] = x

    Wf = torch.fft.rfft2(h)
    blk = xp.unfold(2, T, step).unfold(3, T, step)
    blk = blk.permute(0, 2, 3, 1, 4, 5).reshape(N, Cin, T, T)
    Xf = torch.fft.rfft2(blk)
    Xp = Xf.permute(2, 3, 1, 0).reshape(T * F, Cin, N)
    Wp = Wf.permute(2, 3, 0, 1).reshape(T * F, Cout, Cin)
    Y = torch.bmm(Wp, Xp)                    # (T*F, Cout, N)
    Yv = Y.reshape(T, F, Cout, N).permute(3, 2, 0, 1)   # strided view (N,Cout,T,F)
    y = torch.fft.irfft2(Yv, s=(T, T))
    y = y[:, :, K - 1:, K - 1:]
    y = y.reshape(B, nb, nb, Cout, step, step).permute(0, 3, 1, 4, 2, 5)
    y = y.reshape(B, Cout, nb * step, nb * step)
    return y[:, :, :So, :So].contiguous()


def custom_kernel(data):
    x, w, out = data
    try:
        if (
            x.is_cuda
            and x.dtype == torch.float32
            and x.dim() == 4
            and x.shape[2] == x.shape[3]
            and w.dim() == 4
            and w.shape[2] == w.shape[3]
            and w.shape[1] == x.shape[1]
            and x.is_contiguous()
            and w.is_contiguous()
            and x.shape[2] >= 32
            and w.shape[2] >= 8
            and w.shape[0] >= 16
        ):
            return _fft_conv(x, w, _pick_T(w.shape[2]))
    except Exception:
        pass
    return F.conv2d(x, w, stride=1, padding=0)
