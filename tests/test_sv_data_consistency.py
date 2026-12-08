"""DeconvolutionSV must model the frames as they are prepared. The frames are apodized after the seeing has blurred them
(util.apodize: the mean or the plane taken out, then the window), so the synthetic frames must be the blurred object
with the same preparation, not the blur of an apodized object: near the border the two differ by up to the width of
the PSF. Checked against an independent path: the object the class models blurred by the true PSF with a plain FFT,
then windowed, with that PSF in every node. Without the plane the frames of the test are exactly that blurred object,
so the model must also reproduce the prepared frames; with the plane taken out they differ from it at the border by
the wrap of the plane under the test's periodic blur, which belongs to the test, not to the model."""
import warnings
import numpy as np
import pytest
import torch
import torchmfbd
from test_sv_object_eliminated import NMODES, NF, NPIX, basis_file, config  # noqa: F401  (basis_file is a fixture)

K_TRUE = 7          # the basis atom used as the true PSF (2.4 px wide, off centre)


def atom(basis_file):
    """Atom K_TRUE of the basis, unit area, origin at the corner."""
    psf = torch.tensor(np.load(basis_file)['basis'][K_TRUE].reshape(NPIX, NPIX))
    return torch.fft.ifftshift(psf / psf.sum())


def blurred_frames(basis_file, seed=0):
    """A smooth periodic object of mean 1 and its NF frames, each the object blurred by atom K_TRUE (periodic), no noise."""
    g = torch.Generator().manual_seed(seed)
    k = torch.fft.fftfreq(NPIX) * NPIX
    kk = torch.sqrt(k[:, None]**2 + k[None, :]**2)
    obj = torch.fft.ifft2(torch.complex(torch.randn(NPIX, NPIX, generator=g), torch.randn(NPIX, NPIX, generator=g)) * (kk <= 6) / (1 + kk)).real
    obj = 1.0 + 0.1 * obj / obj.std()
    frame = torch.fft.ifft2(torch.fft.fft2(obj) * torch.fft.fft2(atom(basis_file))).real
    return obj, frame[None, None].expand(1, NF, NPIX, NPIX).clone()


@pytest.mark.parametrize("gradient", [False, True])
def test_synthetic_frames_are_blurred_then_prepared(basis_file, gradient):
    cfg = config(basis_file, 'eliminated')
    cfg['images']['remove_gradient_apodization'] = gradient
    cfg['object1']['cutoff'] = [1.5, 1.5]          # no object filter: the test is about the window, not the band
    obj, fr = blurred_frames(basis_file)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = torchmfbd.DeconvolutionSV(cfg)
        d.add_frames(fr, id_object=0, id_diversity=0, diversity=0.0)
        d.deconvolve(simultaneous_sequences=1, n_iterations=1, batch_size=64)        # set-up of the class's state
    dv = d.device
    data = d.frames_apodized[0].to(dv)

    # the object the class models: the frames lost their plane (gradient) or nothing (the mean is put back)
    o = obj[None].to(dv)
    if gradient:
        o = o - d.plane[0][:, 0].to(dv)

    # the true PSF in every node: atom K_TRUE alone after the softplus and the normalisation
    modes = torch.full((1, NF, NMODES, 2, 2), -1.0, device=dv)
    modes[:, :, K_TRUE] = 1.0
    tt_hr, m_hr = d.grids_to_pixels(torch.zeros(1, NF, 2, 2, 2, device=dv), modes, 1)
    syn, _, _ = d.compute_syn(1, NF, d.fft_filter_image(o, d.mask_diffraction_th[0]), tt_hr, m_hr, True, True, 0)

    # the independent path: blurred by a plain FFT, then prepared as util.apodize prepares frames
    blurred = torch.fft.ifft2(torch.fft.fft2(o) * torch.fft.fft2(atom(basis_file).to(dv))).real[:, None]
    if gradient:
        expected = blurred * d.window
    else:
        mn = blurred.mean(dim=(-1, -2), keepdim=True)
        expected = (blurred - mn) * d.window + mn

    var = float(torch.mean((data - data.mean())**2))
    edge = torch.ones(NPIX, NPIX, dtype=torch.bool, device=dv)
    edge[6:-6, 6:-6] = False
    rel = float(torch.mean((syn - expected)**2)) / var
    rel_edge = float(torch.mean((syn - expected)[..., edge]**2)) / var
    assert rel < 1e-8, f"synthetic frames differ from the blurred, then apodized object: {rel:.2e} of the variance"
    assert rel_edge < 1e-8, f"in the 6-px border: {rel_edge:.2e} of the variance"
    if not gradient:
        rel_data = float(torch.mean((syn - data)**2)) / var
        assert rel_data < 1e-8, f"synthetic frames differ from the prepared frames: {rel_data:.2e} of the variance"
