from task import input_t, output_t
import torch
import torch.nn.functional as F


def _rfft_conv(x, w, nf):
    B, C, H, Wd = x.shape
    K = w.shape[2]
    OH, OW = H - K + 1, Wd - K + 1
    BL = nf - K + 1
    nb = (max(OH, OW) + BL - 1) // BL
    need = nb * BL + K - 1
    xp = x
    if need > H or need > Wd:
        xp = F.pad(x, (0, max(0, need - Wd), 0, max(0, need - H)))
    bl = xp.unfold(2, nf, BL).unfold(3, nf, BL).permute(2, 3, 0, 1, 4, 5)
    nbr, nbc = bl.shape[0], bl.shape[1]
    X = bl.reshape(nbr * nbc, B, C, nf, nf)
    wk = torch.flip(w, [2, 3]).permute(1, 0, 2, 3)
    wk = F.pad(wk, (0, nf - K, 0, nf - K))
    Wf = torch.fft.rfft2(wk, s=(nf, nf))
    Xf = torch.fft.rfft2(X, s=(nf, nf))
    nh, nw = Xf.shape[-2], Xf.shape[-1]
    nbb = Xf.shape[0]
    Wm = Wf.reshape(C, C, nh * nw).permute(2, 1, 0).contiguous()
    Xm = Xf.permute(3, 4, 2, 0, 1).reshape(nh * nw, C, nbb * B).contiguous()
    Y = torch.bmm(Wm, Xm)
    Yh = Y.permute(2, 1, 0).reshape(nbb * B, C, nh, nw).contiguous()
    y = torch.fft.irfft2(Yh, s=(nf, nf)).reshape(nbb, B, C, nf, nf)
    out = torch.empty(B, C, OH, OW, dtype=torch.float32, device=x.device)
    o = K - 1
    for i in range(nbr):
        for j in range(nbc):
            b = i * nbc + j
            y0 = i * BL
            x0 = j * BL
            hh = min(BL, OH - y0)
            ww = min(BL, OW - x0)
            if hh <= 0 or ww <= 0:
                continue
            out[:, :, y0:y0 + hh, x0:x0 + ww] = y[b, :, :, o:o + hh, o:o + ww]
    return out


def custom_kernel(data: input_t) -> output_t:
    input_tensor, kernel, output = data
    x = input_tensor.contiguous()
    w = kernel.contiguous()
    B, C, H, Wd = x.shape
    K = w.shape[2]
    OH, OW = H - K + 1, Wd - K + 1
    prev_tf32 = torch.backends.cudnn.allow_tf32
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    try:
        if OH * OW >= 16384 and K >= 8:
            nf = 64
            if K >= nf:
                nf = 2 * K
            res = _rfft_conv(x, w, nf)
        else:
            res = F.conv2d(x, w, stride=1, padding=0)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench
    output[...] = res
    return output
