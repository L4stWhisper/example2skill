"""FFT (overlap-save) 2D convolution, drop-in for the reference conv2d task.

custom_kernel returns a fresh output tensor computed with a frequency-domain
overlap-save convolution.  A guarded fallback to torch.nn.functional.conv2d
(TF32 disabled, matching the reference's deterministic context) covers any
shape that is outside the verified fast-path family.
"""

import torch
import torch.nn.functional as F

from task import input_t, output_t


# ----------------------------------------------------------------------------
# transform-size helpers
# ----------------------------------------------------------------------------
_PLAN_CACHE = {}


def _fast_len(n):
    """Smallest 2^a * 3^b * 5^c that is >= n (cuFFT-friendly lengths)."""
    best = None
    p2 = 1
    while p2 < 4 * n:
        p3 = p2
        while p3 < 4 * n:
            p5 = p3
            while p5 < 4 * n:
                if p5 >= n and (best is None or p5 < best):
                    best = p5
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best


def _pick_t(k):
    """Transform size for kernel extent k (ranked/test family tuning)."""
    if k <= 8:
        return 16
    if k <= 16:
        return 32
    return 64


def _plan(b, c, s, k, dev):
    """Shape-keyed scratch plan (rebuilt only when the shape changes)."""
    key = (b, c, s, k, dev)
    got = _PLAN_CACHE.get(key)
    if got is not None:
        return got
    t = _pick_t(k)
    if t < k:
        t = _fast_len(k)
    adv = t - k + 1
    out_s = s - k + 1
    nb = (out_s + adv - 1) // adv
    sp = nb * adv + k - 1
    w2 = t // 2 + 1
    n = b * nb * nb
    plan = {
        "t": t,
        "adv": adv,
        "out_s": out_s,
        "nb": nb,
        "sp": sp,
        "w2": w2,
        "n": n,
        "f": t * w2,
        "freq": torch.empty(0),
        "pad": None,
        "y": None,
    }
    _PLAN_CACHE[key] = plan
    return plan


def _weight_spectrum(w, t):
    """(C_out, C_in, T*W2) complex weight spectrum of the flipped kernel."""
    co, ci, k, _ = w.shape
    f = t * (t // 2 + 1)
    flip = w.flip(2, 3)
    # separable: length-T rfft on the last axis, then length-T fft on axis 2
    s1 = torch.fft.rfft(flip, n=t, dim=3)
    s2 = torch.fft.fft(s1, n=t, dim=2)
    return s2.permute(2, 3, 0, 1).reshape(f, co, ci).contiguous()


def _fft_conv(x, w, plan):
    b, c, s, _ = x.shape
    co, ci, k, _ = w.shape
    t = plan["t"]
    adv = plan["adv"]
    nb = plan["nb"]
    sp = plan["sp"]
    w2 = plan["w2"]
    n = plan["n"]
    f = plan["f"]
    out_s = plan["out_s"]

    wf = _weight_spectrum(w, t)

    xp = torch.zeros((b, c, sp, sp), device=x.device, dtype=x.dtype)
    xp[:, :, :s, :s] = x
    st = xp.stride()
    blocks = xp.as_strided(
        (b, c, nb, nb, t, t),
        (st[0], st[1], adv * st[2], adv * st[3], st[2], st[3]),
    )
    xb = blocks.permute(0, 2, 3, 1, 4, 5).reshape(n, c, t, t)
    spec = torch.fft.rfft2(xb)
    # (N, C, T, W2) -> (F, C, N)
    xf = spec.permute(2, 3, 1, 0).reshape(f, c, n).contiguous()
    yf = torch.matmul(wf, xf)  # (F, Co, N)
    yb = yf.permute(2, 1, 0).reshape(n, co, t, w2).contiguous()
    y = torch.fft.irfft2(yb, s=(t, t))
    y = y[:, :, k - 1:, k - 1:]
    y = y.reshape(b, nb, nb, co, adv, adv).permute(0, 3, 1, 4, 2, 5)
    y = y.reshape(b, co, nb * adv, nb * adv)
    out = y[:, :, :out_s, :out_s]
    return out.contiguous()


def custom_kernel(data: input_t) -> output_t:
    input_tensor, kernel, output = data
    fast = (
        input_tensor.is_cuda
        and input_tensor.dtype == torch.float32
        and input_tensor.dim() == 4
        and input_tensor.is_contiguous()
        and kernel.is_cuda
        and kernel.dtype == torch.float32
        and kernel.dim() == 4
        and kernel.is_contiguous()
        and kernel.shape[2] == kernel.shape[3]
        and kernel.shape[0] == input_tensor.shape[1]
        and kernel.shape[1] == input_tensor.shape[1]
        and kernel.shape[2] <= input_tensor.shape[2]
    )
    if fast:
        try:
            out = _fft_conv(input_tensor, kernel, _plan(
                input_tensor.shape[0], input_tensor.shape[1],
                input_tensor.shape[2], kernel.shape[2], input_tensor.device))
            if out.shape == torch.Size((
                input_tensor.shape[0], kernel.shape[0],
                input_tensor.shape[2] - kernel.shape[2] + 1,
                input_tensor.shape[3] - kernel.shape[3] + 1,
            )):
                return out
        except Exception:
            pass
    with torch.backends.cudnn.flags(allow_tf32=False, deterministic=True):
        res = F.conv2d(input_tensor, kernel, stride=1, padding=0)
    return res
