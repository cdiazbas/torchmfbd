"""DeconvolutionSV warps its object with warp_by_shifts, a sum of integer shifts of the image extended by symmetry, in
place of grid_sample, whose gradient for the image scatters with atomic additions. It must be the map of warp() (bilinear,
reflection, align_corners=False): value and gradients, for small flows, flows that move a whole frame by many pixels,
flows that reach past the borders, and flows past max_shifts or the image size, where it falls back to warp(). On the
GPU its gradients must repeat bit for bit."""
import pytest
import torch
import torch.nn.functional as F
from torchmfbd.warp import warp, warp_by_shifts


def _flow(B, H, W, amp, shift, seed, dtype=torch.float64, device='cpu'):
    """A smooth flow (an 8 x 8 grid interpolated to the image) of rms amp, plus a shift of the whole frame of rms shift."""
    gen = torch.Generator().manual_seed(seed)
    c = amp * torch.randn(B, 2, 8, 8, generator=gen, dtype=dtype) + shift * torch.randn(B, 2, 1, 1, generator=gen, dtype=dtype)
    return F.interpolate(c, size=(H, W), mode='bilinear').to(device)


def _value_and_grads(f, img, flow, w, **kw):
    i, fl = img.clone().requires_grad_(True), flow.clone().requires_grad_(True)
    out = f(i, fl, **kw)
    gi, gf = torch.autograd.grad((out * w).sum(), (i, fl))
    return out.detach(), gi, gf


@pytest.mark.parametrize("amp, shift, max_shifts", [(0.3, 0.0, 64), (1.0, 0.0, 64), (0.3, 6.0, 64), (3.0, 0.0, 10_000),
                                                    (1.0, 6.0, 4), (1.0, 30.0, 10_000)])
def test_warp_by_shifts_is_warp(amp, shift, max_shifts):
    torch.manual_seed(0)
    B, C, H, W = 3, 2, 40, 33
    img = torch.randn(B, C, H, W, dtype=torch.float64)
    flow = _flow(B, H, W, amp, shift, seed=1)
    w = torch.randn(B, C, H, W, dtype=torch.float64)
    ref = _value_and_grads(warp, img, flow, w)
    out = _value_and_grads(warp_by_shifts, img, flow, w, max_shifts=max_shifts)
    for a, b in zip(out, ref):
        assert torch.allclose(a, b, rtol=0, atol=1e-12 * float(b.abs().max()))


def test_warp_by_shifts_without_image_gradient():
    torch.manual_seed(2)
    img = torch.randn(4, 1, 32, 32, dtype=torch.float64)
    flow = _flow(4, 32, 32, 0.5, 3.0, seed=3).requires_grad_(True)
    (g_ref,) = torch.autograd.grad(warp(img, flow).sum(), flow)
    (g_out,) = torch.autograd.grad(warp_by_shifts(img, flow).sum(), flow)
    assert torch.allclose(g_out, g_ref, rtol=0, atol=1e-12 * float(g_ref.abs().max()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_warp_by_shifts_gradients_repeat_on_gpu():
    torch.manual_seed(4)
    img = torch.randn(12, 1, 256, 256, device='cuda')
    flow = _flow(12, 256, 256, 0.3, 2.0, seed=5, dtype=torch.float32, device='cuda')
    w = torch.randn(12, 1, 256, 256, device='cuda')
    runs = [_value_and_grads(warp_by_shifts, img, flow, w) for _ in range(3)]
    assert all(torch.equal(a, b) for r in runs[1:] for a, b in zip(runs[0], r))
    ref = _value_and_grads(warp, img, flow, w)
    assert torch.allclose(runs[0][0], ref[0], rtol=0, atol=1e-5)
    assert torch.allclose(runs[0][1], ref[1], rtol=0, atol=1e-5)
