"""FFT (overlap-save) 2D convolution, drop-in for the reference conv2d task.

The fast path is a frequency-domain overlap-save convolution:
  * the (C_out, C_in, K, K) kernel is flipped and zero-padded to the transform
    size T, transformed once per call (fresh weights every scoring iteration),
  * the input is zero-padded to a whole number of overlapping T x T blocks,
  * one batched spectral contraction over channels does the convolution,
  * only the valid (T-K+1) tail of every block is kept and stitched.

All layout moves use 2-D `reshape(..., F).t()` transposes (measured ~3x faster
than the equivalent 4-D permutes on this card).  A guarded fallback to
torch.nn.functional.conv2d with TF32 disabled (the reference's numerics
context) covers every shape outside the verified family.
"""

import torch
import torch.nn.functional as F

from task import input_t, output_t


_PLAN_CACHE = {}
_ZERO_POOL = {}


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


def _pick_t(k, s, c):
    """Transform size; tuned on the ranked shape family (K=32, C=128, S=256)."""
    if k <= 8:
        base = 16 if s <= 160 else 24
    elif k <= 16:
        base = 32 if s <= 160 else 40
    else:
        base = 64 if s <= 160 else 64
    t = _fast_len(max(base, 2 * k - 1))
    # keep the number of overlapping blocks bounded (avoids pathological
    # block counts when T is close to K)
    while t - k + 1 < k and t < 4 * k:
        t = _fast_len(t + 1)
    return t


def _zeros(shape, dev):
    key = (shape, dev)
    z = _ZERO_POOL.get(key)
    if z is None:
        z = torch.zeros(shape, device=dev, dtype=torch.float32)
        _ZERO_POOL[key] = z
    return z


def _plan(b, c, s, k, dev):
    key = (b, c, s, k, str(dev))
    got = _PLAN_CACHE.get(key)
    if got is not None:
        return got
    t = _pick_t(k, s, c)
    adv = t - k + 1
    out_s = s - k + 1
    nb = (out_s + adv - 1) // adv
    plan = {
        "t": t,
        "adv": adv,
        "out_s": out_s,
        "nb": nb,
        "sp": nb * adv + k - 1,
        "w2": t // 2 + 1,
        "n": b * nb * nb,
        "f": t * (t // 2 + 1),
    }
    _PLAN_CACHE[key] = plan
    return plan


def _weight_spectrum(w, t):
    """(F, C_in, C_out) spectrum of the spatially flipped kernel."""
    co, ci, k, _ = w.shape
    w2 = t // 2 + 1
    f = t * w2
    # write the flipped, channel-transposed kernel into the top-left K x K
    # corner of a persistent zero buffer: the padding stays zero across calls
    z = _zeros((ci, co, t, t), w.device)
    z[:, :, :k, :k] = w.flip(2, 3).transpose(0, 1)
    sp = torch.fft.rfft2(z)  # (Ci, Co, T, W2)
    return sp.reshape(ci * co, f).t().contiguous().view(f, ci, co)


def _fft_conv(x, w, plan):
    b, c, s, _ = x.shape
    co, ci, k, _ = w.shape
    t = plan["t"]
    adv = plan["adv"]
    nb = plan["nb"]
    sp_pad = plan["sp"]
    w2 = plan["w2"]
    n = plan["n"]
    f = plan["f"]
    out_s = plan["out_s"]

    wf = _weight_spectrum(w, t)

    xp = torch.zeros((b, c, sp_pad, sp_pad), device=x.device, dtype=x.dtype)
    xp[:, :, :s, :s] = x
    st = xp.stride()
    blocks = xp.as_strided(
        (b, c, nb, nb, t, t),
        (st[0], st[1], adv * st[2], adv * st[3], st[2], st[3]),
    )
    xb = blocks.permute(0, 2, 3, 1, 4, 5).reshape(n, c, t, t)
    spec = torch.fft.rfft2(xb)  # (N, C, T, W2)
    # (N, C, T, W2) -> (F, N, C) via one 2-D transpose (words make it fast)
    xf = spec.reshape(n * c, f).t().contiguous().view(f, n, c)
    yf = torch.matmul(xf, wf)  # (F, N, Co)
    yb = yf.reshape(f, n * co).t().contiguous().view(n, co, t, w2)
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
            plan = _plan(
                input_tensor.shape[0], input_tensor.shape[1],
                input_tensor.shape[2], kernel.shape[2], input_tensor.device)
            want = (
                input_tensor.shape[0], kernel.shape[0],
                input_tensor.shape[2] - kernel.shape[2] + 1,
                input_tensor.shape[3] - kernel.shape[3] + 1,
            )
            if plan["n"] <= 8192:
                out = _fft_conv(input_tensor, kernel, plan)
                if out.shape == torch.Size(want):
                    return out
        except Exception:
            pass
    with torch.backends.cudnn.flags(allow_tf32=False, deterministic=True):
        return F.conv2d(input_tensor, kernel, stride=1, padding=0)
