"""FFT (overlap-save) Conv2D for the conv2d_v2 family, with a guarded fallback.

Semantics: valid cross-correlation, stride 1, no padding, fp32 in/out,
input (B, C, S, S) and kernel (C, C, K, K) -> output (B, C, S-K+1, S-K+1).

The fast path is a classic overlap-save frequency-domain convolution:
  * pad the kernel to the transform size T and flip it spatially so the
    frequency-domain product reproduces cross-correlation;
  * cut the (padded) input into T x T tiles advancing by T-K+1, keeping only
    the K-1 .. T-2 samples of each inverse transform (the rest is circular
    wrap-around contamination);
  * contract input/output channels per frequency bin with one batched
    einsum, then stitch the valid tiles.

Any shape that does not satisfy the guard, or any exception raised in the
fast path, falls back to the plain library computation with TF32 disabled
to match the reference numerics.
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


def _fallback(data: input_t) -> output_t:
    x, w, out = data
    res = F.conv2d(x, w, stride=1, padding=0)
    out[...] = res
    return out


def _next_fast_len(n: int) -> int:
    """Smallest 2^a * 3^b * 5^c >= n (cuFFT-friendly sizes)."""
    best = 1 << max(0, (n - 1).bit_length())
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            v = p35
            while v < n:
                v *= 2
            if v < best:
                best = v
            p35 *= 3
        p5 *= 5
    return best


def _fft_conv(x, w, out, T):
    B, Cin, S, _ = x.shape
    Cout = w.shape[0]
    K = w.shape[2]
    O = S - K + 1
    adv = T - K + 1
    nb = -(-O // adv)
    need = (nb - 1) * adv + T

    if S < need:
        x = F.pad(x, (0, need - S, 0, need - S))
    elif S > need:
        x = x[..., :need, :need]

    blk = x.unfold(2, T, adv).unfold(3, T, adv)
    blk = blk.permute(0, 2, 3, 1, 4, 5).reshape(B * nb * nb, Cin, T, T)
    xf = torch.fft.rfft2(blk)

    wp = w.new_zeros((Cout, Cin, T, T))
    wp[..., :K, :K] = w.flip(2, 3)
    wf = torch.fft.rfft2(wp)

    yf = torch.einsum("nctf,octf->notf", xf, wf)
    del xf, wf
    y = torch.fft.irfft2(yf, s=(T, T))
    del yf

    yv = y.view(B, nb, nb, Cout, T, T).permute(0, 3, 1, 4, 2, 5)
    yv = yv[:, :, :, K - 1:K - 1 + adv, :, K - 1:K - 1 + adv]
    pad = torch.empty(B, Cout, nb * adv, nb * adv, device=x.device, dtype=x.dtype)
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
            T = _next_fast_len(2 * K - 1)
            return _fft_conv(x, w, out, T)
        return _fallback(data)
    except Exception:
        return _fallback(data)
