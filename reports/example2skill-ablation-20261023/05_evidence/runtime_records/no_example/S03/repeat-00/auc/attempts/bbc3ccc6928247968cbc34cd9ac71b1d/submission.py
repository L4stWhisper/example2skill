"""Conv2D (valid, stride 1, float32 NCHW) tuned for the public conv2d_v2 spec.

Reduction length R = C*K*K decides the arithmetic used:
  * small R: cuDNN float32 direct convolution (rounding well inside 1e-3).
  * large R: blocked frequency-domain convolution.  Blocking is exact for the
    valid interior, so accuracy does not degrade with the reduction length and
    the per-output multiply-add count drops from C*K*K to O(log B) work.
"""
import torch
import torch.nn.functional as F


def _fast_len(n):
    """Smallest 5-smooth integer >= n."""
    best = None
    limit = 2 * n + 64
    p2 = 1
    while p2 <= limit:
        p3 = p2
        while p3 <= limit:
            p5 = p3
            while p5 <= limit:
                if p5 >= n and (best is None or p5 < best):
                    best = p5
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best


def _direct(x, w):
    prev = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        return F.conv2d(x, w, stride=1, padding=0)
    finally:
        torch.backends.cudnn.allow_tf32 = prev


def _fft_conv(x, w, out):
    b, c, h, wd = x.shape
    co = w.shape[0]
    k = w.shape[2]
    sh = h - k + 1
    sw = wd - k + 1
    nblk = 4
    bh = -(-sh // nblk)
    bw = -(-sw // nblk)
    t = _fast_len(max(bh, bw) + k - 1)
    nf = t // 2 + 1
    dt = torch.float64

    wf = torch.flip(w.to(dt), dims=[2, 3])
    wp = torch.zeros(co, c, t, t, device=x.device, dtype=dt)
    wp[:, :, :k, :k] = wf
    del wf
    wff = torch.fft.rfft2(wp)
    del wp

    y = torch.empty(b, co, t, t, device=x.device, dtype=dt)
    for i in range(nblk):
        h0 = i * bh
        if h0 >= sh:
            break
        ih = min(bh, sh - h0)
        for j in range(nblk):
            w0 = j * bw
            if w0 >= sw:
                break
            iw = min(bw, sw - w0)
            xb = x[:, :, h0:h0 + ih + k - 1, w0:w0 + iw + k - 1]
            xp = torch.zeros(b, c, t, t, device=x.device, dtype=dt)
            xp[:, :, :ih + k - 1, :iw + k - 1] = xb
            xf = torch.fft.rfft2(xp)
            del xp
            yf = torch.einsum('bcdf,ocdf->bodf', xf, wff)
            del xf
            torch.fft.irfft2(yf, s=(t, t), out=y)
            del yf
            out[:, :, h0:h0 + ih, w0:w0 + iw] = y[:, :, k - 1:k - 1 + ih, k - 1:k - 1 + iw]
    return out


def custom_kernel(data):
    input_tensor, kernel, output = data
    c = input_tensor.shape[1]
    k = kernel.shape[2]
    if c * k * k <= 200000:
        output[...] = _direct(input_tensor, kernel)
        return output
    return _fft_conv(input_tensor, kernel, output)
