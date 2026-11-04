from task import input_t, output_t
import torch
import torch.nn.functional as F


def _rfft_conv(x, w, nf):
    B, C, H, Wd = x.shape
    K = w.shape[2]
    OH, OW = H - K + 1, Wd - K + 1
    BL = nf - K + 1
    nbr = (OH + BL - 1) // BL
    nbc = (OW + BL - 1) // BL
    need_h = nbr * BL + K - 1
    need_w = nbc * BL + K - 1
    xp = x
    if need_h > H or need_w > Wd:
        xp = F.pad(x, (0, max(0, need_w - Wd), 0, max(0, need_h - H)))
    bl = xp.unfold(2, nf, BL).unfold(3, nf, BL).permute(2, 3, 0, 1, 4, 5)
    X = bl.reshape(nbr * nbc, B, C, nf, nf).contiguous()
    wk = torch.flip(w, [2, 3]).permute(1, 0, 2, 3)
    wk = F.pad(wk, (0, nf - K, 0, nf - K))
    Wf = torch.fft.rfft2(wk, s=(nf, nf))
    Xf = torch.fft.rfft2(X, s=(nf, nf))
    nh, nw = Xf.shape[-2], Xf.shape[-1]
    nbb = Xf.shape[0]
    nbins = nh * nw
    Wm = Wf.permute(2, 3, 0, 1).reshape(nbins, C, C)
    Xm = Xf.permute(3, 4, 0, 2, 1).reshape(nbins, nbb, C).contiguous()
    Yt = torch.bmm(Xm, Wm)
    Yh = Yt.permute(1, 2, 0).reshape(nbb, C, nh, nw).contiguous()
    y = torch.fft.irfft2(Yh, s=(nf, nf)).reshape(nbr, nbc, B, C, nf, nf)
    out = torch.empty(B, C, OH, OW, dtype=torch.float32, device=x.device)
    o = K - 1
    for i in range(nbr):
        y0 = i * BL
        hh = min(BL, OH - y0)
        if hh <= 0:
            continue
        for j in range(nbc):
            x0 = j * BL
            ww = min(BL, OW - x0)
            if ww <= 0:
                continue
            out[:, :, y0:y0 + hh, x0:x0 + ww] = y[i, j, :, :, o:o + hh, o:o + ww]
    return out


def custom_kernel(data: input_t) -> output_t:
    input_tensor, kernel, output = data
    x = input_tensor.contiguous()
    w = kernel.contiguous()
    B, C, H, Wd = x.shape
    K = w.shape[2]
    OH, OW = H - K + 1, Wd - K + 1
    pt, pd, pb = (torch.backends.cudnn.allow_tf32,
                  torch.backends.cudnn.deterministic,
                  torch.backends.cudnn.benchmark)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    try:
        if OH * OW >= 16384 and K >= 8:
            nf = 64
            if K >= nf:
                nf = 128
            res = _rfft_conv(x, w, nf)
        else:
            res = F.conv2d(x, w, stride=1, padding=0)
    finally:
        torch.backends.cudnn.allow_tf32 = pt
        torch.backends.cudnn.deterministic = pd
        torch.backends.cudnn.benchmark = pb
    output[...] = res
    return output
