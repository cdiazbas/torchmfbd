"""DeconvolutionSV with optimization.object = eliminated: for the current PSFs the object is the minimum of the weighted
MSE plus a Wiener prior, solved by preconditioned conjugate gradients, and the PSFs move along the gradient of that
profile loss (Danskin). The solver must reach its tolerance, the step must be the gradient of the profile loss, and the
default (object = joint) must stay the fit as released. A small basis of Gaussian PSFs written to a temporary file keeps
the tests on the CPU and independent of the large NMF files."""
import warnings
import numpy as np
import pytest
import torch
import torchmfbd

NPIX, NMODES, NF = 32, 12, 4


@pytest.fixture
def basis_file(tmp_path):
    """Twelve Gaussian PSFs of widths 0.8-3 px, some off centre, and a diffraction PSF, 32 x 32 px."""
    y, x = np.mgrid[:NPIX, :NPIX] - NPIX // 2
    rng = np.random.default_rng(0)
    psfs = []
    for k in range(NMODES):
        s = 0.8 + 2.2 * k / (NMODES - 1)
        dy, dx = rng.normal(0.0, 0.7, 2)
        p = np.exp(-((x - dx)**2 + (y - dy)**2) / (2 * s**2))
        psfs.append(p / p.sum())
    diffraction = np.exp(-(x**2 + y**2) / (2 * 0.8**2))
    # coefficients of 500 'training PSFs': fractions from a Dirichlet distribution (the atoms have unit area)
    coeffs = rng.dirichlet(np.full(NMODES, 0.5), size=500)
    f = tmp_path / "basis.npz"
    np.savez(f, basis=np.array(psfs).reshape(NMODES, -1).astype('float32'), psf_diffraction=diffraction / diffraction.sum(),
             info=np.array([8542.0, 100.0, 0.059, 0.0]), coeffs=coeffs)
    return str(f)


def config(basis_file, object_mode=None, iuwt=False, prior=None):
    c = {
        'telescope': {'diameter': 100.0, 'central_obscuration': 0.0},
        'images': {'n_pixel': NPIX, 'wavelength': 8542.0, 'pix_size': 0.059, 'apodization_border': 4,
                   'remove_gradient_apodization': True},
        'object1': {'wavelength': 8542.0, 'image_filter': 'tophat', 'cutoff': [0.75, 0.75]},
        'optimization': {'gpu': -1, 'transform': 'softplus', 'softplus_scale': 1000.0, 'lr_obj': 0.02, 'lr_modes': 0.08,
                         'lr_tt': 0.003},
        'regularization': {'smooth1': {'variable': 'tiptilt', 'lambda': 0.01}, 'smooth2': {'variable': 'modes', 'lambda': 0.01}},
        'psf': {'model': 'nmf', 'nmax_modes': NMODES, 'filename': basis_file, 'ngrid_modes': 2},
        'initialization': {'object': 'contrast', 'modes_std': 0.0},
        'annealing': {'type': 'linear', 'start_pct': 0.0, 'end_pct': 0.85},
    }
    if object_mode is not None:
        c['optimization']['object'] = object_mode
    if iuwt:
        c['regularization']['iuwt1'] = {'variable': 'object', 'lambda': 0.0003, 'nbands': 3}
    if prior is not None:
        c['psf']['coefficients_prior'] = prior
    return c


def frames(seed=0, sigma=0.01):
    """A smooth object of mean 1 blurred by a different Gaussian PSF in each frame, plus white noise: (1, NF, n, n)."""
    g = torch.Generator().manual_seed(seed)
    k = torch.fft.fftfreq(NPIX) * NPIX
    kk = torch.sqrt(k[:, None]**2 + k[None, :]**2)
    obj = torch.fft.ifft2(torch.complex(torch.randn(NPIX, NPIX, generator=g), torch.randn(NPIX, NPIX, generator=g)) * (kk <= 6) / (1 + kk)).real
    obj = 1.0 + 0.1 * obj / obj.std()
    y, x = torch.meshgrid(torch.fft.fftfreq(NPIX) * NPIX, torch.fft.fftfreq(NPIX) * NPIX, indexing='ij')
    out = []
    for j in range(NF):
        s = 1.0 + 0.4 * j
        p = torch.exp(-(x**2 + y**2) / (2 * s**2)); p = p / p.sum()
        out.append(torch.fft.ifft2(torch.fft.fft2(obj) * torch.fft.fft2(p)).real)
    fr = torch.stack(out)[None] + sigma * torch.randn(1, NF, NPIX, NPIX, generator=g)
    return fr / fr.mean()


def run(cfg, n_iterations=4, seed=0):
    np.random.seed(seed); torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = torchmfbd.DeconvolutionSV(cfg)
        d.add_frames(frames(), id_object=0, id_diversity=0, diversity=0.0)
        d.deconvolve(simultaneous_sequences=1, n_iterations=n_iterations, batch_size=64)
    return d


def test_unknown_object_mode_raises(basis_file):
    with pytest.raises(ValueError, match="optimization.object"):
        torchmfbd.DeconvolutionSV(config(basis_file, 'marginal'))


def test_object_prior_scale_default(basis_file):
    """The scale of the eliminated object's Wiener prior defaults to 0.03: P(f) comes from the blurred mean frame, so
    1 is too strong by the mean MTF^2 and smooths the small scales away."""
    assert torchmfbd.DeconvolutionSV(config(basis_file, 'eliminated')).object_prior_scale == 0.03
    cfg = config(basis_file, 'eliminated')
    cfg['optimization']['object_prior_scale'] = 0.1
    assert torchmfbd.DeconvolutionSV(cfg).object_prior_scale == 0.1


def test_joint_is_the_default(basis_file):
    """Without the key the fit is object = joint, bit for bit."""
    a = run(config(basis_file))
    b = run(config(basis_file, 'joint'))
    assert a.object_mode == 'joint'
    assert torch.equal(a.obj[0], b.obj[0])
    assert torch.equal(a.modes_lr, b.modes_lr)


def test_object_regularizations_are_ignored_with_a_warning(basis_file):
    with pytest.warns(UserWarning, match="does not use the object regularizations"):
        np.random.seed(0); torch.manual_seed(0)
        d = torchmfbd.DeconvolutionSV(config(basis_file, 'eliminated', iuwt=True))
        d.add_frames(frames(), id_object=0, id_diversity=0, diversity=0.0)
        d.deconvolve(simultaneous_sequences=1, n_iterations=1, batch_size=64)


def test_solver_on_a_known_quadratic(basis_file):
    """solve_object on grad(o) = A o - b, A a circulant blur plus a diagonal: residual below the tolerance, and the
    solution of the linear system."""
    d = torchmfbd.DeconvolutionSV(config(basis_file, 'eliminated'))
    g = torch.Generator().manual_seed(1)
    k = torch.fft.fftfreq(NPIX)
    otf = torch.exp(-(k[:, None]**2 + k[None, :]**2) / (2 * 0.1**2))
    diag = 0.05 + 0.05 * torch.rand(1, NPIX, NPIX, generator=g)
    A = lambda o: torch.fft.ifft2(torch.fft.fft2(o) * otf**2).real + diag * o
    x_true = torch.randn(1, NPIX, NPIX, generator=g)
    b = A(x_true)
    grad = lambda o: A(o) - b
    symbol = d.object_preconditioner(grad, x_true)
    x, k_it, rel = d.solve_object(torch.zeros_like(b), grad, symbol)
    assert rel <= d.object_cg_tol
    assert k_it < d.object_cg_maxiter
    assert torch.linalg.norm(x - x_true) / torch.linalg.norm(x_true) < 1e-2


def test_eliminated_fit_reaches_the_tolerance_and_lowers_the_loss(basis_file):
    d = run(config(basis_file, 'eliminated'), n_iterations=15)
    assert max(d.cg_residuals) <= d.object_cg_tol or max(d.cg_iterations) == d.object_cg_maxiter
    assert np.mean(np.array(d.cg_residuals) <= d.object_cg_tol) > 0.9
    loss = d.loss.cpu().numpy()
    assert np.all(np.isfinite(loss)) and loss[-1] < loss[0]
    assert torch.all(torch.isfinite(d.obj[0]))


def test_step_is_the_gradient_of_the_profile_loss(basis_file):
    """Danskin: with the object solved to the tolerance, the gradient of the loss at the solved object with respect to
    the modes is the derivative of the profile loss min_o [MSE + prior]; checked along a random direction by centred
    finite differences, re-solving the object at each point."""
    cfg = config(basis_file, 'eliminated')
    cfg['optimization']['object_cg_tol'] = 1e-6
    cfg['optimization']['object_cg_maxiter'] = 400
    d = run(cfg, n_iterations=1)
    dv = d.device
    fr = d.frames_apodized[0].to(dv); sig = d.sigma[0].to(dv)
    w = torch.mean(sig**2, dim=1, keepdim=True) / (sig**2 + 1e-10)
    batches = [np.arange(NF)]
    lam, scl = d.wiener_prior(fr, sig, 1)
    g = torch.Generator().manual_seed(2)
    modes = (0.05 + 0.1 * torch.rand(1, NF, NMODES, 2, 2, generator=g)).to(dv)
    tt = (0.3 * torch.randn(1, NF, 2, 2, 2, generator=g)).to(dv)
    v = torch.randn(modes.shape, generator=g).to(dv); v = v / torch.linalg.norm(v)

    def profile(m, with_grad=False):
        with torch.no_grad():
            tt_hr, m_hr = d.grids_to_pixels(tt, m, 1)
        grad = lambda o: d.object_gradient(0, o, tt_hr, m_hr, fr, w, batches, lam, scl, True, True)
        o0 = d.obj[0].clone() - d.plane[0][:, 0].to(dv)
        o, _, rel = d.solve_object(o0, grad, d.object_preconditioner(grad, o0))
        assert rel <= 1e-5
        m = m.clone().requires_grad_(with_grad)
        tt_hr, m_hr = d.grids_to_pixels(tt, m, 1)
        loss, _ = d.data_loss(0, o, tt_hr, m_hr, fr, w, batches)
        loss = loss + scl * torch.sum(lam * torch.abs(torch.fft.fft2(o))**2)
        if with_grad:
            return torch.autograd.grad(loss, m)[0]
        return float(loss)

    danskin = float(torch.sum(profile(modes, True) * v))
    eps = 2e-3
    fd = (profile(modes + eps * v) - profile(modes - eps * v)) / (2 * eps)
    assert danskin != 0.0
    assert abs(fd - danskin) <= 0.05 * abs(danskin)
