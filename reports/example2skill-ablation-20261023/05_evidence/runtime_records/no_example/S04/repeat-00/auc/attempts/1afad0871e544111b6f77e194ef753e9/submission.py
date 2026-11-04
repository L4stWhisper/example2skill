from task import input_t, output_t
import math
import torch


# ---------------------------------------------------------------------------
# Blocked (overlap-save) FP32 FFT convolution.
#
# For a K x K kernel the direct cost is O(K^2) multiply-adds per output, while
# a frequency-domain formulation costs O(log B) per point on a B x B tile.
# Large kernels therefore win big.  Tiles are laid out so that every frequency
# bin's channel contraction becomes one batched complex GEMM; the valid region
# of each tile (the last B-K+1 rows/cols of the circular result) is exact.
# All transforms and the contraction run in complex64 / fp32.
# ---------------------------------------------------------------------------

def _tile_cost(blk, K, C, O, T):
    F = blk * (blk // 2 + 1)
    lg = math.log2(blk)
    fft = (O * C + T * C) * blk * blk * lg
    gemm = F * O * C * T * 8.0
    return fft * 2.0 + gemm


def _workspace_bytes(blk, K, C, O, T):
    F = blk * (blk // 2 + 1)
    return (8.0 * (F * C * T * 2.0 + F * O * C) + 4.0 * T * C * blk * blk
            + 4.0 * T * O * blk * blk)


def _pick_block(K, OH, OW, C, O):
    best = None
    for blk in (32, 40, 48, 56, 64, 80, 96, 128, 160, 192, 256, 320, 512):
        if blk < K:
            continue
        hop = blk - K + 1
        nh = -(-OH // hop)
        nw = -(-OW // hop)
        T = nh * nw
        if _workspace_bytes(blk, K, C, O, T) > 10e9:
            continue
        cost = _tile_cost(blk, K, C, O, T)
        if best is None or cost < best[0]:
            best = (cost, blk)
    if best is None:
        return max(K, 32)
    return best[1]


def _fft_conv(x, w):
    B, C, H, W = x.shape
    O, C2, K, K2 = w.shape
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

    F = blk * (blk // 2 + 1)
    Xf = torch.fft.rfft2(tiles, dim=(-2, -1)).reshape(T, C, F)
    Xf = Xf.permute(2, 1, 0).contiguous()                   # [F,C,T]
    del tiles

    wf = torch.flip(w, dims=(2, 3)).contiguous()
    Kf = torch.fft.rfft2(wf, s=(blk, blk)).reshape(O, C, F)
    Kf = Kf.permute(2, 0, 1).contiguous()                   # [F,O,C]

    Yf = torch.matmul(Kf, Xf)                                # [F,O,T]
    del Kf, Xf
    Yf = Yf.permute(2, 1, 0).contiguous().reshape(T, O, blk, blk // 2 + 1)
    y = torch.fft.irfft2(Yf, s=(blk, blk), dim=(-2, -1))     # [T,O,blk,blk]
    del Yf
    y = y[:, :, K - 1:K - 1 + hop, K - 1:K - 1 + hop]        # valid interior
    y = y.permute(0, 2, 3, 1).reshape(B, nh, nw, hop, hop, O)
    out = y.new_zeros(B, O, nh * hop, nw * hop)
    out[:, :, :nh * hop, :nw * hop] = (
        y.permute(0, 5, 1, 3, 2, 4).reshape(B, O, nh * hop, nw * hop)
    )
    return out[:, :, :OH, :OW]


def custom_kernel(data: input_t) -> output_t:
    """2D convolution, stride 1, no padding."""
    input_tensor, kernel, output = data
    x = input_tensor.contiguous()
    w = kernel.contiguous()
    torch.backends.cuda.matmul.allow_tf32 = False
    y = _fft_conv(x, w)
    output[...] = y
    return output
