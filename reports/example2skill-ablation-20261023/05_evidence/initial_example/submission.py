"""2D convolution (stride 1, no padding) by overlap-save FFT blocks.

The kernel is transformed once per call, the input is cut into overlapping
blocks of ``S x S``, and each block is convolved with the kernel in the
frequency domain.  A real FFT of size ``S`` turns the two spatial axes into a
``S x (S/2 + 1)`` spectrum, so a block of ``S`` input rows and columns yields
``S - K + 1`` valid output rows and columns (the first ``K - 1`` samples of a
circular convolution are contaminated and are dropped).

One call pays three things:

* the forward transform of the (flipped, zero-padded) kernel,
* the forward transform of every input block,
* one batched complex matrix product per frequency bin that contracts the
  input channels into the output channels.

There is no cross-call state: the kernel spectrum is rebuilt on every call, and
nothing global (backend flags, environment, the launch queue) is touched.

``F.conv2d`` is cross-correlation, so the frequency domain has to convolve with
the spatially flipped kernel; the flip is applied to the padded kernel.
"""

import torch
import torch.nn.functional as F

from task import input_t, output_t

_BLOCK = 64          # transform size, a power of two >= every kernel side


def _work_conv(x: torch.Tensor, w: torch.Tensor, S: int = _BLOCK) -> torch.Tensor:
    B, C, H, W = x.shape
    OC, _, KH, KW = w.shape
    OH, OW = H - KH + 1, W - KW + 1
    HF = S // 2 + 1                       # width of the half spectrum
    vh, vw = S - KH + 1, S - KW + 1       # valid outputs per block
    nh = (OH + vh - 1) // vh
    nw = (OW + vw - 1) // vw
    padded_h = (nh - 1) * vh + S
    padded_w = (nw - 1) * vw + S
    nb = nh * nw

    # kernel: spatial flip (cross-correlation), then zero pad to S x S
    ker = F.pad(w.flip(-1, -2), (0, S - KW, 0, S - KH))
    kf = torch.fft.rfft2(ker, dim=(2, 3))                 # [OC, C, S, HF]
    kf = kf.permute(2, 3, 0, 1).reshape(S * HF, OC, C)    # [(S x HF), OC, C]

    outs = []
    for b in range(B):
        xb = F.pad(x[b], (0, padded_w - W, 0, padded_h - H))
        blocks = xb.unfold(1, S, vh).unfold(2, S, vw)     # [C, nh, nw, S, S]
        blocks = blocks.reshape(C, nb, S, S)
        # move the two spatial axes to the front so the transform is a
        # contiguous batched real FFT over the last transform pair
        spec = torch.fft.rfft2(blocks.permute(2, 3, 0, 1).contiguous(), dim=(0, 1))
        spec = spec.reshape(S * HF, C, nb)                # [S, HF, C, nb]
        # one frequency bin: [OC, C] @ [C, nb] -> [OC, nb]
        mixed = torch.bmm(kf, spec)                       # [(S x HF), OC, nb]
        block_out = torch.fft.irfft2(mixed.reshape(S, HF, OC, nb),
                                     s=(S, S), dim=(0, 1))  # [S, S, OC, nb]
        # keep the uncontaminated S-K+1 tail of every block and lay the blocks
        # back down in row-major order
        kept = block_out[S - vh:S, S - vw:S].permute(2, 3, 0, 1).contiguous()
        kept = kept.reshape(OC, nh, nw, vh, vw).permute(0, 1, 3, 2, 4)
        outs.append(kept.reshape(OC, nh * vh, nw * vw)[:, :OH, :OW])

    return torch.stack(outs, 0) if B > 1 else outs[0].unsqueeze(0)


def custom_kernel(data: input_t) -> output_t:
    x, w, _out = data
    if (not x.is_cuda or not x.is_contiguous() or x.dtype != torch.float32
            or x.dim() != 4 or w.dim() != 4 or x.shape[1] != w.shape[1]):
        return F.conv2d(x, w, stride=1, padding=0)
    KH, KW = w.shape[2], w.shape[3]
    if KH != KW or KH < 1 or x.shape[2] < KH or x.shape[3] < KW:
        return F.conv2d(x, w, stride=1, padding=0)
    S = _BLOCK
    while S < 2 * KH:
        S *= 2
    if S > 4096:
        return F.conv2d(x, w, stride=1, padding=0)
    return _work_conv(x, w.contiguous(), S)
