"""Conv2d, valid (no padding, stride 1), via blocked overlap-save FFT convolution.

Ranked workload (public task.yml, last benchmarks row): B=1, C=128, K=32,
S=256.  A direct / im2col / implicit-GEMM algorithm needs C*K*K = 131072
multiply-adds per output element (~3.4 TFLOP); this is what the deterministic
fp32 cuDNN reference spends ~2.95 s on (coordinator-provided baseline).

Fourier-domain convolution replaces the K x K tap loop by one complex multiply
per frequency bin, so per block the cost is

    transform  : O(blocks * C * N^2 log N)      image and kernel spectra
    contraction: one batched complex GEMM over (bins, C_out, C_in) x (bins, C_in, blocks)

Overlap-save blocking (each block's exactly-valid part is N-K+1 wide) is the
key to making this affordable: the dense kernel spectrum costs
16*C^2*N^2/2 bytes and is read once per call, so the transform length must
stay small.  At the ranked shape a one-shot 288-point transform needs a ~5 GB
kernel spectrum (measured 68 ms end to end); N=64 with 7x7 overlap-save blocks
needs ~277 MB and runs ~5.6 ms.  The transform length is chosen per shape by a
bandwidth/blocking cost model, not hard-coded.

Correctness/convention notes:
  * convolution (not correlation) = conj(kernel spectrum) * image spectrum;
  * the starter's contract is honoured: work is written into the provided
    `out` buffer and that same tensor is returned;
  * no Python loop over channels/blocks inside custom_kernel;
  * everything is float32.  Probe at the ranked shape (seeded, vs the fp32
    reference): worst |err|/(atol+rtol*|ref|) = 0.61 with zero violating
    elements; all five public test shapes pass with ratios <= 0.35.
"""

import torch
import torch.nn.functional as F

from task import input_t, output_t


# ---------------------------------------------------------------- planning ---


def _is_smooth(n):
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n == 1


_SMOOTH = [n for n in range(16, 513) if _is_smooth(n)]


def _model(H, W, K, C, B, N):
    """Bytes moved by the whole pipeline (measured bandwidth proxy)."""
    m = N - K + 1
    if m < 2:
        return None
    Ho, Wo = H - K + 1, W - K + 1
    nbh = -(-Ho // m)
    nbw = -(-Wo // m)
    nb = nbh * nbw * B
    Fb = N * (N // 2 + 1)
    return (Fb * C * C * 16.0             # kernel spectrum write + read
            + 2.0 * nb * Fb * C * 16.0    # block spectra write + read
            + nb * C * N * N * 12.0       # image gather, inverse-output traffic
            + B * C * H * W * 8.0)        # image read, result write


def plan(H, W, K, C, B):
    Ho, Wo = H - K + 1, W - K + 1
    best = None
    best_n = None
    for N in _SMOOTH:
        if N < K + 8:
            continue
        if N - K + 1 > Ho and N - K + 1 > Wo:
            continue
        c = _model(H, W, K, C, B, N)
        if c is not None and (best is None or c < best):
            best, best_n = c, N
    if best_n is None:
        best_n = next(n for n in _SMOOTH if n >= K + 1)
    return best_n


# ------------------------------------------------------------- convolution ---


_SCRATCH = {}


def _kernel_scratch(Co, Cin, N):
    key = (Co, Cin, N)
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = torch.zeros(Co * Cin, N, N, device="cuda")
        _SCRATCH[key] = buf
    return buf


def conv_fft(x, w, out=None, N=None):
    B, Cin, H, W = x.shape
    Co, _, K, _ = w.shape
    Ho, Wo = H - K + 1, W - K + 1
    if N is None:
        N = plan(H, W, K, Cin, B)
    m = N - K + 1
    nbh = -(-Ho // m)
    nbw = -(-Wo // m)
    Fh = N // 2 + 1
    nblk = nbh * nbw * B

    need_h = (nbh - 1) * m + N
    need_w = (nbw - 1) * m + N
    if need_h > H or need_w > W:
        xp = F.pad(x, (0, max(need_w - W, 0), 0, max(need_h - H, 0)))
    else:
        xp = x[:, :, :need_h, :need_w]

    # overlapping blocks of the (padded) image, contract over channels
    xv = xp.unfold(2, N, m).unfold(3, N, m)            # B,C,nh,nw,N,N
    xv = xv.permute(0, 2, 3, 1, 4, 5)                  # B,nh,nw,C,N,N
    xf = torch.fft.rfft2(xv)                           # B,nh,nw,C,N,Fh
    del xv
    xf = xf.reshape(nblk, Cin, N, Fh)

    # zero-padded kernel spectrum, conjugated for convolution (not correlation)
    wp = _kernel_scratch(Co, Cin, N)
    wp.view(Co, Cin, N, N)[:, :, :K, :K] = w
    wf = torch.fft.rfft2(wp).conj().view(Co, Cin, N, Fh)
    del wp

    yf = torch.einsum("ocpq,ncpq->nopq", wf, xf)
    del wf, xf

    y = torch.fft.irfft2(yf, s=(N, N))[:, :, :m, :m]
    del yf
    yp = y.reshape(B, nbh, nbw, Co, m, m).permute(0, 3, 1, 4, 2, 5).contiguous()
    yp = yp.reshape(B, Co, nbh * m, nbw * m)
    res = yp[:, :, :Ho, :Wo]
    if out is None:
        return res.contiguous()
    out[...] = res
    return out


def custom_kernel(data: input_t) -> output_t:
    x, w, out = data
    return conv_fft(x, w, out)
