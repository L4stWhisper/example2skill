import torch
import torch.nn.functional as F


_MAX_BYTES = 1_200_000_000
_KCHUNK = 8192


def _conv_im2col(x, w, out):
    B, C, H, W = x.shape
    O, _, kh, kw = w.shape
    oh = H - kh + 1
    ow = W - kw + 1
    K = C * kh * kw
    assert K == w[0].numel()

    wm = w.reshape(O, K)
    if not x.is_contiguous():
        x = x.contiguous()
    if not wm.is_contiguous():
        wm = wm.contiguous()
    x = x.to(memory_format=torch.contiguous_format)

    ncol_max = max(1, _MAX_BYTES // (4 * K))
    rows = max(1, min(oh, ncol_max // ow))

    res = out.view(B, O, oh * ow)
    for b in range(B):
        xb = x[b]
        for r0 in range(0, oh, rows):
            r1 = min(oh, r0 + rows)
            ncol = (r1 - r0) * ow
            xs = xb[:, r0:r1 + kh - 1, :]
            col = F.unfold(xs.unsqueeze(0), (kh, kw))[0]
            acc = None
            for k0 in range(0, K, _KCHUNK):
                k1 = min(K, k0 + _KCHUNK)
                part = torch.matmul(wm[:, k0:k1], col[k0:k1])
                if acc is None:
                    acc = torch.zeros(part.shape, dtype=torch.float64, device=part.device)
                acc += part.double()
            res[b, :, r0 * ow:r1 * ow] = acc.float()
            del col, acc
    return out


def custom_kernel(data):
    x, w, out = data
    return _conv_im2col(x, w, out)
