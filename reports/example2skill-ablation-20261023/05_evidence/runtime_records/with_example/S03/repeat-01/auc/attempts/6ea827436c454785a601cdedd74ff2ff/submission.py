"""FFT overlap-save Conv2D, with a guarded cuDNN fallback."""
import torch
import torch.nn.functional as F


def _pick_t(k):
    t = 32
    while t < 2 * k - 1:
        t *= 2
    return t


def _fft_conv(x, w, t, out):
    b, c, s, _ = x.shape
    co, ci, k, _ = w.shape
    osz = s - k + 1
    step = t - k + 1
    n = (osz + step - 1) // step
    nb = n * n
    pad = (n - 1) * step + t - s
    xp = F.pad(x, (0, pad, 0, pad)) if pad > 0 else x
    patches = xp.unfold(2, t, step).unfold(3, t, step).reshape(b, c, nb, t, t)
    th = t // 2 + 1
    bins = t * th
    wpad = torch.zeros(co, ci, t, t, device=x.device, dtype=x.dtype)
    wpad[:, :, :k, :k] = w.flip(2, 3)
    wf = torch.fft.rfft2(wpad, dim=(-2, -1))
    wf = wf.permute(2, 3, 0, 1).reshape(bins, co, ci)
    xf = torch.fft.rfft2(patches, dim=(-2, -1))
    xf = xf.permute(3, 4, 1, 0, 2).reshape(bins, ci, b * nb)
    y = torch.bmm(wf.contiguous(), xf.contiguous())
    y = y.reshape(t, th, co, b, nb).permute(3, 2, 4, 0, 1)
    yr = torch.fft.irfft2(y, s=(t, t), dim=(-2, -1))
    yv = yr[:, :, :, k - 1:, k - 1:]
    yv = yv.reshape(b, co, n, n, step, step).permute(0, 1, 2, 4, 3, 5)
    yv = yv.reshape(b, co, n * step, n * step)
    out.copy_(yv[:, :, :osz, :osz])


def custom_kernel(data):
    x, w, out = data
    if (
        x.is_cuda and x.dtype == torch.float32 and x.dim() == 4 and w.dim() == 4
        and x.is_contiguous() and w.is_contiguous()
        and w.shape[0] == x.shape[1] and w.shape[1] == x.shape[1]
        and w.shape[2] == w.shape[3] and x.shape[2] == x.shape[3]
        and x.shape[2] >= w.shape[2] and w.shape[2] >= 8
    ):
        try:
            _fft_conv(x, w, _pick_t(w.shape[2]), out)
            return out
        except Exception:
            pass
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False, allow_tf32=False):
        r = F.conv2d(x, w, stride=1, padding=0)
    out[...] = r
    return out
