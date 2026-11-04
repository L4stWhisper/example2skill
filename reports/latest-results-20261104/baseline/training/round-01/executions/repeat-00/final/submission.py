"""Variant knobs: fp32 forward/inverse transforms, fp64 contraction."""
import torch
import torch.nn.functional as F
torch.backends.cudnn.allow_tf32 = False
OPT = dict(I32=True, O32=True, K32=True)
_B = {}

def custom_kernel(data):
    x, w, out = data
    B, C, H, W = x.shape
    O, C2, K, K2 = w.shape
    if K != K2 or x.dtype != torch.float32 or K < 2 or K > 64 or C != O:
        out[...] = F.conv2d(x, w, stride=1, padding=0); return out
    L = 32 if K <= 8 else 64
    while L <= K: L *= 2
    Ly = Lx = L
    Sy = Sx = L - K + 1
    OH, OW = H - K + 1, W - K + 1
    ny = -(-OH // Sy); nx = -(-OW // Sx)
    Hp = (ny-1)*Sy + Ly; Wp = (nx-1)*Sx + Lx
    Vx = Lx//2+1; NT = B*ny*nx; Fn = Ly*Vx
    dev = x.device
    idt = torch.float32 if OPT['I32'] else torch.float64
    ck = (B, C, Hp, Wp, idt)
    cv = _B.get(ck)
    if cv is None:
        cv = torch.zeros(C, B, Hp, Wp, dtype=idt, device=dev); _B[ck] = cv
    cv[:, :, :H, :W] = x.permute(1, 0, 2, 3)
    cs = cv.stride()
    view = cv.as_strided((C, B, ny, nx, Ly, Lx),
                         (cs[0], cs[1], Sy*cs[2], Sx*cs[3], cs[2], cs[3]))
    patches = view.reshape(C, NT, Ly, Lx).contiguous()
    Xf = torch.fft.rfft2(patches)
    del patches
    Xg = Xf.reshape(C, NT, Fn).permute(2, 0, 1)
    Xg = Xg.contiguous() if Xf.dtype == torch.complex128 else Xg.to(torch.complex128)
    del Xf
    mk = (O, C, K, Ly, Lx)
    wk = _B.get(mk)
    if wk is None:
        wk = torch.zeros(O*C, Ly, Lx, dtype=torch.float32, device=dev); _B[mk] = wk
    wk[:, :K, :K] = w.flip(2, 3).reshape(O*C, K, K)
    Wf = torch.fft.rfft2(wk)
    Wg = Wf.reshape(O, C, Fn).permute(2, 0, 1).to(torch.complex128)
    del Wf
    Yg = torch.bmm(Wg, Xg)
    del Wg, Xg
    Y = Yg.reshape(Ly, Vx, O, NT).permute(3, 2, 0, 1)
    del Yg
    # inverse in complex64; the mosaic/crop path then runs in float32 and is
    # widened only by the assignment into the float32 output
    Yt = torch.fft.irfft2(Y.to(torch.complex64), s=(Ly, Lx))
    del Y
    K1 = K - 1
    blk = Yt[:, :, K1:K1+Sy, K1:K1+Sx].permute(1, 0, 2, 3)
    del Yt
    tiled = blk.reshape(O, B, ny, nx, Sy, Sx).permute(0, 1, 2, 4, 3, 5).reshape(O, B, ny*Sy, nx*Sx)
    out[...] = tiled[:, :, :OH, :OW].permute(1, 0, 2, 3)
    return out
