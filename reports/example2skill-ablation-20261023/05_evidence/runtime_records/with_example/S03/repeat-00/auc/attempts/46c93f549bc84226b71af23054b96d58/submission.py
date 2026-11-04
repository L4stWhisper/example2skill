"""FFT overlap-save Conv2D (stride 1, no padding) with guard + fallback."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

_SCRATCH = {}


def _pick_T(K):
    T = 32
    while T < 2 * K:
        T *= 2
    return T


def _buf(key, shape, dtype, device):
    b = _SCRATCH.get(key)
    if b is None or b.shape != shape or b.dtype != dtype or b.device != device:
        b = torch.zeros(shape, dtype=dtype, device=device)
        _SCRATCH[key] = b
    return b


def _fft_conv(x, w, T):
    B, Cin, S, _ = x.shape
    Cout, Cin2, Kh, Kw = w.shape
    K = Kh
    So = S - K + 1
    step = T - K + 1
    nb = (So + step - 1) // step
    H = max(S, (nb - 1) * step + T)
    dev = x.device
    dt = torch.float32

    key_h = ("h", Cout, Cin, K, T, dev)
    h = _SCRATCH.get(key_h)
    if h is None:
        h = torch.zeros(Cout, Cin, T, T, dtype=dt, device=dev)
        _SCRATCH[key_h] = h
    h[:, :, :K, :K] = w.flip(2, 3)

    key_x = ("x", B, Cin, S, H, T, dev)
    xp = _SCRATCH.get(key_x)
    if xp is None:
        xp = torch.zeros(B, Cin, H, H, dtype=dt, device=dev)
        _SCRATCH[key_x] = xp
    xp[:, :, :S, :S] = x

    Wf = torch.fft.rfft2(h)
    blk = xp.unfold(2, T, step).unfold(3, T, step)
    blk = blk.permute(0, 2, 3, 1, 4, 5).reshape(B * nb * nb, Cin, T, T)
    Xf = torch.fft.rfft2(blk)
    N = Xf.shape[0]
    Fb = T // 2 + 1
    Xp = Xf.permute(2, 3, 1, 0).reshape(T * Fb, Cin, N)
    Wp = Wf.permute(2, 3, 0, 1).reshape(T * Fb, Cout, Cin)
    Y = torch.bmm(Wp, Xp).reshape(T, Fb, Cout, N).permute(3, 2, 0, 1).contiguous()
    y = torch.fft.irfft2(Y, s=(T, T))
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
