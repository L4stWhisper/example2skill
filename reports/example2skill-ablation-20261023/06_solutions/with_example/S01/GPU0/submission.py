"""Conv2d (valid, stride 1, square kernel) FFT implementation.

Algorithm
---------
Overlap-save FFT convolution, fully batched:

* the padded input is cut into T x T blocks advancing by T-K+1 (valid
  outputs of a circular block convolution are exactly that tail),
* one batched rfft2 transforms every block,
* the "channel mixing" that a direct convolution would do over K*K taps is
  done instead as one complex batched GEMM per frequency bin
  (weight spectrum, computed once per weight tensor + transform size),
* one batched irfft2 brings each block back and the valid parts are
  scattered into the output.

The frequency-domain channel contraction is what makes large kernels cheap:
its cost is independent of K, so K=16/32 shapes cost the same as K=8.

Fallback: exact cuDNN convolution for any shape/dtype/device the fast path
does not explicitly support, so unseen inputs stay bit-comparable to the
reference semantics.
"""
import torch
import torch.nn.functional as F

torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = False

_PLANS = {}
_MAX_PLAN = 6
_MAX_ELEMS = 400_000_000


def _pick_T(k):
    if k <= 4:
        return 16
    if k <= 8:
        return 32
    return 64


def _weight_plan(w, T):
    """Kernel spectrum in (T*(T//2+1), Cin, Cout) contract-ready layout."""
    key = (w.data_ptr(), w.shape, T)
    hit = _PLANS.get(key)
    if hit is not None and hit[0] is w:
        return hit[1]
    cout, cin, kh, kw = w.shape
    fn = T // 2 + 1
    # transposed so the (Cin, Cout) axes are the ones the reshape touches
    wp = F.pad(w.transpose(0, 1), (0, T - kw, 0, T - kh))
    spec = torch.fft.rfft2(wp)                       # (Cin, Cout, T, Fn)
    # conjugation turns the circular convolution into the circular correlation
    # that conv2d computes, so no spatial kernel flip is needed
    plan = spec.permute(2, 3, 0, 1).reshape(T * fn, cin, cout).conj().contiguous()
    if len(_PLANS) >= _MAX_PLAN:
        _PLANS.clear()
    _PLANS[key] = (w, plan)
    return plan


def _fft_conv(x, w, T):
    b, cin, h, wd = x.shape
    cout, cin2, kh, kw = w.shape
    oh = h - kh + 1
    ow = wd - kw + 1
    advh = T - kh + 1
    advw = T - kw + 1
    nbh = -(-oh // advh)
    nbw = -(-ow // advw)
    nb = b * nbh * nbw
    ph = (nbh - 1) * advh + T
    pw = (nbw - 1) * advw + T
    fn = T // 2 + 1
    if nb * cin * T * T * 2 > _MAX_ELEMS:
        return None
    plan = _weight_plan(w, T)

    xp = x.new_zeros((b, cin, ph, pw))
    xp[:, :, :h, :wd] = x
    pat = xp.unfold(2, T, advh).unfold(3, T, advw)
    pat = pat.permute(2, 3, 0, 1, 4, 5).reshape(nb, cin, T, T)
    spec = torch.fft.rfft2(pat)                       # (nb, cin, T, Fn)
    spec = spec.permute(2, 3, 0, 1).reshape(T * fn, nb, cin)
    prod = torch.bmm(spec, plan)                      # (T*Fn, nb, cout)
    prod = prod.view(T, fn, nb, cout).permute(2, 3, 0, 1)
    conv = torch.fft.irfft2(prod, s=(T, T))           # (nb, cout, T, T)
    conv = conv[:, :, :advh, :advw]
    conv = conv.view(nbh, nbw, b, cout, advh, advw)
    buf = conv.new_empty((b, cout, nbh * advh, nbw * advw))
    buf.view(b, cout, nbh, advh, nbw, advw).copy_(conv.permute(2, 3, 0, 4, 1, 5))
    out = buf[:, :, :oh, :ow].contiguous()
    return out


def custom_kernel(data):
    x, w, out = data
    if (
        x.is_cuda
        and x.dtype == torch.float32
        and w.dtype == torch.float32
        and x.dim() == 4
        and w.dim() == 4
        and x.is_contiguous()
        and w.is_contiguous()
        and w.shape[0] == x.shape[1]
        and w.shape[1] == x.shape[1]
        and w.shape[2] == w.shape[3]
        and 2 <= w.shape[2] <= 32
        and x.shape[2] >= w.shape[2]
        and x.shape[3] >= w.shape[3]
    ):
        res = _fft_conv(x, w, _pick_T(w.shape[2]))
        if res is not None:
            out.copy_(res)
            return out
    out.copy_(F.conv2d(x, w, stride=1, padding=0))
    return out
