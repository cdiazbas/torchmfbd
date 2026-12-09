"""DeconvolutionSV spreads its grid of modes and tip-tilt over the patch with util.upsample_bilinear, two matrix
products in place of F.interpolate(mode='bilinear'). It must be the same map, value and gradient, for any grid and
patch size, and on the GPU its gradient must repeat bit for bit (that of F.interpolate scatters with atomic additions)."""
import pytest
import torch
import torch.nn.functional as F
from torchmfbd import util

SIZES = [(8, 8, 256, 256), (2, 2, 128, 128), (5, 7, 64, 96), (16, 16, 16, 16), (12, 9, 40, 33)]


@pytest.mark.parametrize("gy, gx, ny, nx", SIZES)
def test_upsample_bilinear_is_f_interpolate(gy, gx, ny, nx):
    torch.manual_seed(0)
    x = torch.randn(3, 5, gy, gx, dtype=torch.float64, requires_grad=True)
    w = torch.randn(3, 5, ny, nx, dtype=torch.float64)
    ref = F.interpolate(x, size=(ny, nx), mode='bilinear')
    (g_ref,) = torch.autograd.grad((ref * w).sum(), x)
    out = util.upsample_bilinear(x, (ny, nx))
    (g_out,) = torch.autograd.grad((out * w).sum(), x)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, rtol=0, atol=1e-12)
    assert torch.allclose(g_out, g_ref, rtol=0, atol=1e-12)


def test_upsample_bilinear_float32_and_5d():
    torch.manual_seed(1)
    x = torch.randn(2, 4, 6, 8, 8)
    ref = F.interpolate(x.reshape(-1, 6, 8, 8), size=(128, 128), mode='bilinear').reshape(2, 4, 6, 128, 128)
    out = util.upsample_bilinear(x, (128, 128))
    assert out.dtype == torch.float32
    assert torch.allclose(out, ref, rtol=0, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_upsample_bilinear_gradient_repeats_on_gpu():
    torch.manual_seed(2)
    x0 = torch.randn(192, 46, 8, 8, device='cuda')
    w = torch.randn(192, 46, 128, 128, device='cuda')
    grads = []
    for _ in range(3):
        x = x0.clone().requires_grad_(True)
        (util.upsample_bilinear(x, (128, 128)) * w).sum().backward()
        grads.append(x.grad)
    assert all(torch.equal(grads[0], g) for g in grads[1:])
