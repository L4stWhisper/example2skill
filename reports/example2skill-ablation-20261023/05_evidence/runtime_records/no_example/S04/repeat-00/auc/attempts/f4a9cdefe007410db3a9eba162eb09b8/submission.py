from task import input_t, output_t
import torch


# ---------------------------------------------------------------------------
# Blocked (overlap-save) FP32 FFT convolution.
#
# For a K x K kernel the direct cost is O(K^2) multiply-adds per output, while
# the frequency-domain form costs O(log B) per point on a B x B tile, so large
# kernels win big.  Tiles are arranged so every frequency bin's channel
# contraction is one batched complex GEMM; the valid part of each circular tile
# result (its last B-K+1 rows/cols) is exact, giving a linear convolution.
# All transforms and the contraction run in complex64 (fp32 real/imag).
# ---------------------------------------------------------------------------

def _pick_block(K, OH, OW, C, O):
    """FFT tile side.  B = 2K keeps the circular overlap loss at (B-hop)/B = K/2K
    while keeping the tile small enough that the per-(o,c) kernel transform, the
    batched channel GEMM and the intermediate buffers all stay cheap.
    """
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

    F = blk * (blk // 2 + 1)
    Xf = torch.fft.rfft2(tiles, dim=(-2, -1)).reshape(T, C, F)
    Xf = Xf.permute(2, 1, 0).contiguous()                   # [F,C,T]
    del tiles

    wf = torch.flip(w, dims=(2, 3)).contiguous()
    Kf = torch.fft.rfft2(wf, s=(blk, blk)).reshape(O, C, F)
    Kf = Kf.permute(2, 0, 1).contiguous()                   # [F,O,C]
    del wf

    Yf = torch.matmul(Kf, Xf)                               # [F,O,T]
    del Kf, Xf
    Yf = Yf.permute(2, 1, 0).reshape(T, O, blk, blk // 2 + 1)
    y = torch.fft.irfft2(Yf, s=(blk, blk), dim=(-2, -1))    # [T,O,blk,blk]
    del Yf
    y = y[:, :, K - 1:K - 1 + hop, K - 1:K - 1 + hop]       # valid interior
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
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        y = _fft_conv(x, w)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    output[...] = y
    return output
