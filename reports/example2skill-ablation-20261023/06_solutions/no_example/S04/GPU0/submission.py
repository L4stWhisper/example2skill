from task import input_t, output_t
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Blocked (overlap-save) FP32 FFT convolution.
#
# For a K x K kernel the direct cost is O(K^2) multiply-adds per output, while
# the frequency-domain form costs O(log B) per point on a B x B tile, so large
# kernels win big.  Tiles are arranged so every frequency bin's channel
# contraction is one batched complex GEMM; the valid part of each circular tile
# result (its last B-K+1 rows/cols) is exact, giving a linear convolution.
# All transforms and the contraction run in complex64 (fp32 components).
# The frequency-major repacking between the transforms and the GEMM is done by
# a small Triton transpose kernel (real/imag pairs interleaved), which is ~3x
# faster than torch's generic permute+copy.
# ---------------------------------------------------------------------------

@triton.jit
def _pack_freq_major(src, dst, D0, D1, D2, B0: tl.constexpr, B2: tl.constexpr):
    """[D0, D1, D2] complex64 -> [D2, D1, D0] complex64."""
    d1 = tl.program_id(0)
    p0 = tl.program_id(1)
    p2 = tl.program_id(2)
    i0 = p0 * B0 + tl.arange(0, B0)
    i2 = p2 * B2 + tl.arange(0, B2)
    m = (i0[:, None] < D0) & (i2[None, :] < D2)
    base = src + d1 * (D2 * 2) + i0[:, None] * (D1 * D2 * 2) + i2[None, :] * 2
    a = tl.load(base, mask=m, other=0.0)
    b = tl.load(base + 1, mask=m, other=0.0)
    out = tl.interleave(tl.trans(a), tl.trans(b))
    j = tl.arange(0, 2 * B0) + p0 * (2 * B0)
    o = dst + i2[:, None] * (D1 * D0 * 2) + d1 * (D0 * 2) + j[None, :]
    tl.store(o, out, mask=(i2[:, None] < D2) & (j[None, :] < 2 * D0))


def _freq_major(x):
    """Transpose a contiguous [D0, D1, D2] complex tensor to [D2, D1, D0]."""
    d0, d1, d2 = x.shape
    out = torch.empty(d2, d1, d0, device=x.device, dtype=x.dtype)
    grid = (d1, triton.cdiv(d0, 16), triton.cdiv(d2, 16))
    _pack_freq_major[grid](
        x.view(torch.float32), out.view(torch.float32), d0, d1, d2, 16, 16
    )
    return out


def _pick_block(K, OH, OW, C, O):
    """FFT tile side: B = 2K balances the circular overlap loss (K/B) against the
    per-(out,in)-channel kernel transform, which grows with B^2."""
    blk = min(max(2 * K, 32), 512)
    while blk < 1024:
        hop = blk - K + 1
        nh = -(-OH // hop)
        nw = -(-OW // hop)
        T = nh * nw
        f = blk * (blk // 2 + 1)
        need = 8.0 * (2.0 * f * C * T + f * O * C) + 8.0 * T * O * blk * blk
        if need <= 10e9:
            break
        blk *= 2
    return blk


def _fft_conv(x, w):
    B, C, H, W = x.shape
    O = w.shape[0]
    K = w.shape[2]
    OH = H - K + 1
    OW = W - K + 1
    blk = _pick_block(K, OH, OW, C, O)
    hop = blk - K + 1
    nh = -(-OH // hop)
    nw = -(-OW // hop)
    PSh = (nh - 1) * hop + blk
    PSw = (nw - 1) * hop + blk

    xp = x.new_zeros(B, C, PSh, PSw)
    xp[:, :, :H, :W] = x
    tiles = xp.unfold(2, blk, hop).unfold(3, blk, hop)      # [B,C,nh,nw,blk,blk]
    T = B * nh * nw
    tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(T, C, blk, blk).contiguous()
    del xp

    F = blk * (blk // 2 + 1)
    Xf = torch.fft.rfft2(tiles, dim=(-2, -1)).reshape(T, C, F)
    del tiles
    Xf = _freq_major(Xf)                                     # [F,C,T]

    wf = torch.flip(w, dims=(2, 3)).contiguous()
    Kf = torch.fft.rfft2(wf, s=(blk, blk)).reshape(O, C, F)
    Kf = Kf.permute(2, 0, 1).contiguous()                    # [F,O,C]
    del wf

    Yf = torch.matmul(Kf, Xf)                                # [F,O,T]
    del Kf, Xf
    Yt = _freq_major(Yf)                                     # [T,O,F]
    del Yf
    y = torch.fft.irfft2(
        Yt.view(T, O, blk, blk // 2 + 1), s=(blk, blk), dim=(-2, -1)
    )                                                         # [T,O,blk,blk]
    del Yt
    y = y[:, :, K - 1:K - 1 + hop, K - 1:K - 1 + hop]        # valid interior
    y = y.permute(0, 2, 3, 1).reshape(B, nh, nw, hop, hop, O)
    # every element of the (nh*hop) x (nw*hop) plane is written by some tile, so
    # no zero fill is needed; the final crop is the only remaining copy.
    out = y.new_empty(B, O, nh * hop, nw * hop)
    dst = out.view(B, O, nh, hop, nw, hop).permute(2, 4, 0, 1, 3, 5)
    dst.copy_(y.permute(0, 1, 2, 5, 3, 4).reshape(B, nh, nw, O, hop, hop).permute(1, 2, 0, 3, 4, 5))
    return out[:, :, :OH, :OW]


def custom_kernel(data: input_t) -> output_t:
    """2D convolution, stride 1, no padding."""
    input_tensor, kernel, output = data
    x = input_tensor.contiguous()
    w = kernel.contiguous()
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        y = _fft_conv(x, w)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    output[...] = y
    return output
