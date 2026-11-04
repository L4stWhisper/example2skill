import torch
import torch.nn.functional as F


def _pick_t(k):
    t = 32
    while t < k:
        t *= 2
    return t


def _fft_conv(x, w, t, chunk_elems=6_000_000):
    b, c, s, _ = x.shape
    co, ci, k, _ = w.shape
    out = s - k + 1
    step = t - k + 1
    n = (out + step - 1) // step
    sp = (n - 1) * step + t
    pad = sp - s
    if pad > 0:
        xp = F.pad(x, (0, pad, 0, pad))
    else:
        xp = x
    patches = xp.unfold(2, t, step).unfold(3, t, step).reshape(b, c, n * n, t, t)
    nb = n * n
    th = t // 2 + 1
    wp = F.pad(w.flip(2, 3), (0, t - k, 0, t - k))
    wf = torch.fft.rfft2(wp, dim=(-2, -1)).permute(2, 3, 0, 1).reshape(t * th, co, ci)
    bins = t * th
    yv_all = torch.empty(b, co, nb, step, step, device=x.device, dtype=x.dtype)
    cpb = max(1, chunk_elems // max(1, bins * c))
    for i0 in range(0, nb, cpb):
        i1 = min(nb, i0 + cpb)
        pc = patches[:, :, i0:i1]
        xr = torch.fft.rfft2(pc, dim=(-2, -1))
        xr = xr.permute(3, 4, 1, 0, 2).reshape(bins, c, (i1 - i0) * b)
        y = torch.bmm(wf, xr)
        y = y.reshape(t, th, co, b, i1 - i0).permute(3, 2, 4, 0, 1)
        yr = torch.fft.irfft2(y, s=(t, t), dim=(-2, -1))
        yv_all[:, :, i0:i1] = yr[:, :, :, k - 1:, k - 1:]
    tmp = yv_all.reshape(b, co, n, n, step, step).permute(0, 1, 2, 4, 3, 5).reshape(b, co, n * step, n * step)
    return tmp[:, :, :out, :out]


def custom_kernel(data):
    x, w, out = data
    if (
        x.is_cuda and x.dtype == torch.float32 and x.dim() == 4 and w.dim() == 4
        and x.is_contiguous() and w.is_contiguous()
        and w.shape[0] == x.shape[1] and w.shape[1] == x.shape[1]
        and w.shape[2] == w.shape[3] and x.shape[2] == x.shape[3]
        and x.shape[2] >= w.shape[2] and w.shape[2] >= 12
    ):
        try:
            r = _fft_conv(x, w, _pick_t(w.shape[2]))
            out[...] = r
            return out
        except Exception:
            pass
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False, allow_tf32=False):
        r = F.conv2d(x, w, stride=1, padding=0)
    out[...] = r
    return out
