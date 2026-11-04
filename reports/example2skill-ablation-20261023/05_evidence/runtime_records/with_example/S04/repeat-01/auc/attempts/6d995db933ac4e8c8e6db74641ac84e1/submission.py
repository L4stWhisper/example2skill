"""Fast Conv2D (valid, stride 1, no padding) matching the task reference.

Algorithm
---------
The reference oracle calls ``F.conv2d`` inside ``DeterministicContext`` (TF32
off, cuDNN deterministic).  On this card cuDNN then falls back to a very slow
implicit-GEMM kernel (~3 s for the ranked shape).  Plain fp32 cuDNN outside
that context is not faster for this shape either; TF32 is fast but its
worst-case error is ~430x the task tolerance on the ranked shape, so it is
unusable.

Instead we use an overlap-save FFT convolution:
  * pad the image once and cut it into T x T blocks advancing by L = T-K+1;
  * rfft2 each block, multiply in the frequency domain with the rfft2 of the
    spatially flipped (cross-correlation) zero-padded kernel, contracting over
    channels with one batched complex matmul per frequency bin;
  * irfft2 and keep the last L x L samples of each block (the first K-1 are
    circularly contaminated), then stitch the blocks.
Numerics: pure fp32/complex64 arithmetic, measured worst-case
``|err| / (atol + rtol*|ref|)`` well below 1 across the declared shape family.

Every fast path is guarded; anything unexpected (non-CUDA, non-fp32, shape
mismatch, allocation failure, exception) falls back to the plain reference
computation, which is always correct.
"""

import torch
import torch.nn.functional as F

from task import input_t, output_t

# Match the numeric mode of the reference oracle (TF32 off) for every path.
torch.backends.cudnn.allow_tf32 = False


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _fft_conv(x: torch.Tensor, w: torch.Tensor, T: int) -> torch.Tensor:
    """Overlap-save FFT cross-correlation.  x: (B,C,S,S), w: (C,C,K,K)."""
    B, C, S, _ = x.shape
    Co, Ci, K, _ = w.shape
    out = S - K + 1
    L = T - K + 1
    nb = (out + L - 1) // L
    span = (nb - 1) * L + T

    xp = x.new_zeros((B, C, span, span))
    xp[:, :, :S, :S] = x
    blocks = xp.unfold(2, T, L).unfold(3, T, L)          # (B,C,nb,nb,T,T)
    bh = torch.fft.rfft2(blocks, dim=(-2, -1))           # (B,C,nb,nb,T,F)
    del blocks, xp

    # FFT of the spatially flipped (cross-correlation) kernel.
    wp = x.new_zeros((Co, Ci, T, T))
    wp[:, :, :K, :K] = w.flip(-1, -2)
    wh = torch.fft.rfft2(wp, dim=(-2, -1))               # (Co,Ci,T,F)
    del wp

    nbin = T * (T // 2 + 1)
    A = wh.permute(2, 3, 0, 1).reshape(nbin, Co, Ci)
    Bm = bh.permute(4, 5, 1, 0, 2, 3).reshape(nbin, Ci, B * nb * nb)
    O = torch.bmm(A, Bm)                                 # (nbin,Co,B*nb*nb)
    del A, Bm, wh, bh

    yb = O.reshape(T, T // 2 + 1, Co, B, nb, nb).permute(3, 4, 5, 2, 0, 1)
    del O
    yb = torch.fft.irfft2(yb, s=(T, T), dim=(-2, -1))
    yb = yb[..., K - 1:K - 1 + L, K - 1:K - 1 + L]       # (B,nb,nb,Co,L,L)
    out_t = yb.permute(0, 3, 1, 4, 2, 5).reshape(B, Co, nb * L, nb * L)
    return out_t[:, :, :out, :out].contiguous()


def _plain(input_tensor: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    return F.conv2d(input_tensor, kernel, stride=1, padding=0)


def _use_fft(B: int, C: int, S: int, K: int) -> bool:
    if K < 12:
        return False
    if K >= S:
        return False
    if C < 8:
        return False
    # keep the number of complex frequency bins bounded
    T = _next_pow2(2 * K)
    return T <= 128


def custom_kernel(data: input_t) -> output_t:
    input_tensor, kernel, output = data
    try:
        if (
            input_tensor.is_cuda
            and kernel.is_cuda
            and input_tensor.dtype == torch.float32
            and kernel.dtype == torch.float32
            and input_tensor.dim() == 4
            and kernel.dim() == 4
            and input_tensor.is_contiguous()
            and kernel.is_contiguous()
        ):
            B, C, S, _ = input_tensor.shape
            Co, Ci, K, Kw = kernel.shape
            if Ci == C and K == Kw and K <= S:
                if _use_fft(B, C, S, K):
                    T = _next_pow2(2 * K)
                    out = _fft_conv(input_tensor, kernel, T)
                    output[...] = out
                    return output
    except Exception:
        pass
    output[...] = _plain(input_tensor, kernel)
    return output
