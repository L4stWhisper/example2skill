"""FFT-based exact Conv2D (no padding, stride 1) with guarded fallback.

Algorithm: overlap-save frequency-domain convolution.  The overlap-save block
size T is chosen so that T >= K; each block advances by T-K+1 valid samples.
All weight-derived spectra are rebuilt inside the measured call, only
shape-keyed scratch buffers are reused.
"""
import torch
import torch.nn.functional as F

torch.backends.cudnn.allow_tf32 = False

_SCRATCH = {}

# kernel size -> transform size (measured on the target card)
_T_FOR_K = ((8, 32), (16, 64), (32, 64), (48, 64), (64, 128), (128, 256))


def _pick_T(K):
    for kmax, T in _T_FOR_K:
        if K <= kmax:
            return T
    return None


def _scratch(shape, like):
    key = (shape, like.dtype, like.device)
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = torch.zeros(shape, dtype=like.dtype, device=like.device)
        _SCRATCH[key] = buf
    return buf


def _fft_conv(x, w):
    B, C, S, _ = x.shape
    Co, Ci, K, _ = w.shape
    O = S - K + 1
    T = _pick_T(K)
    if T is None or T > 512:
        return None
    step = T - K + 1
    nb = (O + step - 1) // step
    Sp = (nb - 1) * step + T
    if Sp > S:
        x = F.pad(x, (0, Sp - S, 0, Sp - S))
    else:
        x = x[:, :, :Sp, :Sp]

    npos = B * nb * nb
    blk = x.unfold(2, T, step).unfold(3, T, step)           # (B,C,nb,nb,T,T)
    X = blk.permute(0, 2, 3, 1, 4, 5).reshape(npos, C, T, T)
    Xf = torch.fft.rfft2(X, dim=(-2, -1))                   # (npos,C,T,T/2+1)
    Fb = T * (T // 2 + 1)
    X2 = Xf.view(npos, C, Fb).permute(2, 1, 0).contiguous()  # (Fb,C,npos)

    # kernel spectrum; transform axes are leading so no transpose is needed
    Wp = _scratch((T, T, Co, Ci), w)
    Wp.zero_()
    Wp[:K, :K] = torch.flip(w, dims=(-1, -2)).permute(2, 3, 0, 1)
    W2 = torch.fft.rfft2(Wp, dim=(0, 1)).reshape(Fb, Co, Ci)

    Y = torch.bmm(W2, X2)                                   # (Fb,Co,npos)
    Y2 = Y.permute(2, 0, 1).contiguous().view(npos, T, T // 2 + 1, Co)
    y = torch.fft.irfft2(Y2.permute(0, 3, 1, 2), s=(T, T))  # (npos,Co,T,T)
    yc = y[:, :, K - 1:, K - 1:]
    canvas = yc.view(B, nb, nb, Co, step, step).permute(0, 3, 1, 4, 2, 5)
    canvas = canvas.reshape(B, Co, nb * step, nb * step)
    return canvas[:, :, :O, :O].contiguous()


def custom_kernel(data):
    x, w, out = data
    try:
        if (
            x.is_cuda and w.is_cuda
            and x.dtype == torch.float32 and w.dtype == torch.float32
            and x.dim() == 4 and w.dim() == 4
            and x.is_contiguous() and w.is_contiguous()
            and w.size(2) == w.size(3)
            and w.size(1) == x.size(1)
            and 1 <= w.size(2) <= 128
            and x.size(2) == x.size(3) and x.size(2) >= w.size(2)
            and out.shape == (x.size(0), w.size(0),
                              x.size(2) - w.size(2) + 1, x.size(3) - w.size(3) + 1)
        ):
            res = _fft_conv(x, w)
            if res is not None:
                out[...] = res
                return out
    except Exception:
        pass
    out[...] = F.conv2d(x, w, stride=1, padding=0)
    return out
