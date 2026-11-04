"""FFT (overlap-save) Conv2D for the conv2d_v2 family, with a guarded fallback.

Semantics: valid cross-correlation, stride 1, no padding, fp32 in/out,
input (B, C, S, S) and kernel (C, C, K, K) -> output (B, C, S-K+1, S-K+1).

Fast path (classic overlap-save frequency-domain convolution):
  * zero-pad the kernel into a T x T window and flip it spatially so the
    frequency-domain product reproduces cross-correlation;
  * cut the (padded) input into T x T tiles advancing by T-K+1 and keep only
    the samples K-1 .. T-1 of each inverse transform (the first K-1 are
    circular wrap-around contamination);
  * contract input/output channels per frequency bin with one batched matmul;
  * stitch the valid tiles into the provided output tensor.

Scratch tensors are reused across calls (keyed by shape only, never by input
values) so the measured call only pays for the real arithmetic.  Any shape
outside the guard, or any exception in the fast path, falls back to the plain
library computation with TF32 disabled to match the reference numerics.
"""

from typing import TypedDict, TypeVar, Tuple
import torch
import torch.nn.functional as F

from task import input_t, output_t

# The oracle runs cuDNN with TF32 disabled; pin the same numerics here.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

input_t = TypeVar("input_t", bound=Tuple[torch.Tensor, torch.Tensor, torch.Tensor])
output_t = TypeVar("output_t", bound=torch.Tensor)

_SCRATCH = {}


def _buf(key, shape, device, dtype):
    b = _SCRATCH.get(key)
    if b is None or tuple(b.shape) != tuple(shape):
        b = torch.zeros(shape, device=device, dtype=dtype)
        _SCRATCH[key] = b
    return b


def _fallback(data: input_t) -> output_t:
    x, w, out = data
    res = F.conv2d(x, w, stride=1, padding=0)
    out[...] = res
    return out


def _fft_conv(x, w, out, T):
    B, Cin, S, _ = x.shape
    Cout, K = w.shape[0], w.shape[2]
    O = S - K + 1
    adv = T - K + 1
    nb = -(-O // adv)
    need = (nb - 1) * adv + T
    f2 = T // 2 + 1
    nblk = B * nb * nb

    if need > S:
        xp = _buf(("x", B, Cin, need), (B, Cin, need, need), x.device, x.dtype)
        xp[:, :, :S, :S] = x
    else:
        xp = x[..., :need, :need]

    blk = xp.unfold(2, T, adv).unfold(3, T, adv)
    blk = blk.permute(0, 2, 3, 1, 4, 5).reshape(nblk, Cin, T, T)
    xf = torch.fft.rfft2(blk)

    # -> [T*f2, nblk, Cin] with the frequency axes leading (cheap for bmm)
    xb = xf.permute(2, 3, 0, 1).reshape(T * f2, nblk, Cin)

    wp = _buf(("w", Cout, Cin, T, K), (Cout, Cin, T, T), w.device, w.dtype)
    wp[:, :, :K, :K] = w.flip(2, 3)
    wf = torch.fft.rfft2(wp)
    # [T*f2, Cin, Cout]: contract the input-channel axis
    wb = wf.permute(2, 3, 1, 0).reshape(T * f2, Cin, Cout)

    yf = torch.bmm(xb, wb)
    del xb, wb

    y = torch.fft.irfft2(yf.view(T, f2, nblk, Cout).permute(2, 3, 0, 1), s=(T, T))
    del yf, xf, wf

    yv = y.view(B, nb, nb, Cout, T, T).permute(0, 3, 1, 4, 2, 5)
    yv = yv[:, :, :, K - 1:K - 1 + adv, :, K - 1:K - 1 + adv]
    pad = _buf(("p", B, Cout, nb, adv), (B, Cout, nb * adv, nb * adv), x.device, x.dtype)
    pad.view(B, Cout, nb, adv, nb, adv).copy_(yv)
    out[...] = pad[:, :, :O, :O]
    return out


def custom_kernel(data: input_t) -> output_t:
    try:
        x, w, out = data
        if (
            x.is_cuda
            and w.is_cuda
            and x.dtype == torch.float32
            and w.dtype == torch.float32
            and x.dim() == 4
            and w.dim() == 4
            and x.is_contiguous()
            and w.is_contiguous()
            and x.shape[1] == w.shape[1]
            and x.shape[0] == out.shape[0]
            and w.shape[0] == out.shape[1]
            and w.shape[2] == w.shape[3]
            and x.shape[2] == x.shape[3]
            and x.shape[2] - w.shape[2] + 1 == out.shape[2]
            and x.shape[3] - w.shape[3] + 1 == out.shape[3]
        ):
            K = w.shape[2]
            T = 1
            while T < 2 * K - 1:
                T *= 2
            return _fft_conv(x, w, out, T)
        return _fallback(data)
    except Exception:
        return _fallback(data)
