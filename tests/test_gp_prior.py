"""Does the object prior (Deconvolution.add_object_prior) do what it says? With mean 0, a variance at the cap and no
extras the PSFs are those of the plain fit bit for bit; a tight prior gives back its mean; the error of the PSFs as noise
gives back the mean too; the evidence changes the fit; the refusals. series.prior_variance: the departure from the blend
grows with the gap on a drifting field. Whether it restores better is measured on series with a truth (exchange/,
2026-12-08/09), not here."""
import copy
import numpy as np
import pytest
import torch
import yaml
import torchmfbd
from torchmfbd import series
from test_time_solver import HERE


def _cfg():
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg["optimization"]["filter_loss"] = "wiener"
    cfg["optimization"]["half_spectrum"] = False
    cfg.pop("object2", None)
    cfg["regularization"] = {}
    return cfg


def _burst(make_synthetic_frames, cfg, seed=0, sigma=0.01):
    obj, frames = make_synthetic_frames(cfg, 1, 5, sigma, seed=seed, static=True)
    return obj[0], frames[0][None]            # (n, n), (1, 5, n, n)


def _fit(frames, cfg, prior=None, iterations=3):
    d = torchmfbd.Deconvolution(copy.deepcopy(cfg))
    torch.manual_seed(0)
    d.add_frames(frames, sigma=0.01, id_object=0, id_diversity=0, diversity=0.0)
    if prior is not None:
        d.add_object_prior(**prior)
    d.deconvolve(infer_object=False, optimizer="adam", simultaneous_sequences=10, n_iterations=iterations)
    return d


def test_null_prior_leaves_the_psfs(make_synthetic_frames):
    cfg = _cfg()
    obj, frames = _burst(make_synthetic_frames, cfg)
    n = frames.shape[-1]
    d0 = _fit(frames, cfg)
    d1 = _fit(frames, cfg, dict(mean=np.zeros((1, n, n), np.float32), variance=np.full((n, n), 1e30, np.float32), evidence=False))
    assert torch.equal(d0.modes, d1.modes)


def test_tight_prior_gives_its_mean(make_synthetic_frames):
    # a prior far tighter than the data: the object is the mean (through the diffraction mask)
    cfg = _cfg()
    obj, frames = _burst(make_synthetic_frames, cfg)
    n = frames.shape[-1]
    mean = (1.0 + 0.1 * np.random.default_rng(3).standard_normal((1, n, n))).astype(np.float32)
    d = _fit(frames, cfg, dict(mean=mean, variance=np.full((n, n), 1e-12, np.float32)))
    ref = torchmfbd.util.apodize(torch.tensor(mean)[:, None], d.window, gradient=d.remove_gradient_apodization)[0][:, 0]
    ref = torch.fft.ifft2(torch.fft.fft2(ref.double()) * d.mask_diffraction_th[0].cpu()).real
    b = d.npix_apod
    o = d.obj[0][0].cpu().double()
    assert torch.allclose(o[b:-b, b:-b], ref[0][b:-b, b:-b], atol=2e-3, rtol=0)


def test_tight_prior_gives_its_mean_with_its_own_plane(make_synthetic_frames):
    # with remove_gradient_apodization the plane (mean value and gradient) is taken out of the frames and of the mean alike;
    # a prior far tighter than the data must give back the mean's plane, not the frames' (here a strong ramp the mean has not)
    cfg = _cfg()
    cfg["images"]["remove_gradient_apodization"] = True
    obj, frames = _burst(make_synthetic_frames, cfg)
    n = frames.shape[-1]
    ramp = 0.3 * np.linspace(-1.0, 1.0, n)[None, None, None, :]
    frames = frames + (torch.tensor(ramp, dtype=frames.dtype) if isinstance(frames, torch.Tensor) else ramp.astype(frames.dtype))
    mean = (1.0 + 0.1 * np.random.default_rng(5).standard_normal((1, n, n))).astype(np.float32)
    d = _fit(frames, cfg, dict(mean=mean, variance=np.full((n, n), 1e-12, np.float32)))
    ap, plane = torchmfbd.util.apodize(torch.tensor(mean)[:, None], d.window, gradient=True)
    ref = torch.fft.ifft2(torch.fft.fft2(ap[:, 0].double()) * d.mask_diffraction_th[0].cpu()).real + plane[:, 0].double()
    b = d.npix_apod
    assert torch.allclose(d.obj[0][0].cpu().double()[b:-b, b:-b], ref[0][b:-b, b:-b], atol=2e-3, rtol=0)


def test_psf_error_gives_the_mean(make_synthetic_frames):
    # with a huge error of the PSFs the data carry nothing: the object is the mean, whatever the variance
    cfg = _cfg()
    obj, frames = _burst(make_synthetic_frames, cfg)
    n = frames.shape[-1]
    mean = (1.0 + 0.1 * np.random.default_rng(4).standard_normal((1, n, n))).astype(np.float32)
    d = _fit(frames, cfg, dict(mean=mean, variance=np.full((n, n), 1.0, np.float32), psf_error=1e12))
    ref = torchmfbd.util.apodize(torch.tensor(mean)[:, None], d.window, gradient=d.remove_gradient_apodization)[0][:, 0]
    ref = torch.fft.ifft2(torch.fft.fft2(ref.double()) * d.mask_diffraction_th[0].cpu()).real
    b = d.npix_apod
    assert torch.allclose(d.obj[0][0].cpu().double()[b:-b, b:-b], ref[0][b:-b, b:-b], atol=2e-3, rtol=0)


def test_evidence_changes_the_fit(make_synthetic_frames):
    cfg = _cfg()
    obj, frames = _burst(make_synthetic_frames, cfg)
    n = frames.shape[-1]
    p = dict(mean=np.ones((1, n, n), np.float32), variance=np.full((n, n), 10.0, np.float32))
    a = _fit(frames, cfg, dict(p, evidence=False)).modes
    b = _fit(frames, cfg, dict(p, evidence=True)).modes
    assert not torch.equal(a, b) and bool(torch.isfinite(b).all())


def test_refused(make_synthetic_frames):
    cfg = _cfg()
    obj, frames = _burst(make_synthetic_frames, cfg)
    n = frames.shape[-1]
    d = torchmfbd.Deconvolution(copy.deepcopy(cfg))
    with pytest.raises(ValueError, match="frames first"):
        d.add_object_prior(np.zeros((1, n, n)), np.ones((n, n)))
    d.add_frames(frames, sigma=0.01, id_object=0, id_diversity=0, diversity=0.0)
    with pytest.raises(ValueError, match="prior mean of shape"):
        d.add_object_prior(np.zeros((2, n, n)), np.ones((n, n)))
    with pytest.raises(ValueError, match="finite and > 0"):
        d.add_object_prior(np.zeros((1, n, n)), np.zeros((n, n)))
    with pytest.raises(ValueError, match="needs `uninformed`"):
        d.add_object_prior(np.zeros((1, n, n)), np.ones((n, n)), transfer=np.ones((1, n, n)))
    with pytest.raises(ValueError, match="psf_error"):
        d.add_object_prior(np.zeros((1, n, n)), np.ones((n, n)), psf_error=-1.0)
    c2 = copy.deepcopy(cfg); c2["optimization"]["loss_type"] = "marginal"
    d2 = torchmfbd.Deconvolution(c2)
    d2.add_frames(frames, sigma=0.01, id_object=0, id_diversity=0, diversity=0.0)
    d2.add_object_prior(np.zeros((1, n, n)), np.ones((n, n)))
    with pytest.raises(NotImplementedError, match="joint loss"):
        d2.deconvolve(infer_object=False, optimizer="adam", simultaneous_sequences=10, n_iterations=1)


def test_prior_variance_grows_with_the_gap():
    # a field drifting 0.5 px per step: the blend of two sources moves the field back, the departure grows with the gap
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["images"]["n_pixel"] = 64; cfg["images"]["apodization_border"] = 8
    g = np.random.default_rng(1)
    n, T = 160, 9
    f = np.fft.fftfreq(n); k = np.hypot(*np.meshgrid(f, f, indexing="ij")); k[0, 0] = 1
    base = np.fft.fft2(g.standard_normal((n, n))) * k**-1.5
    fx = np.fft.fftfreq(n)[None, :]
    imgs = []
    for t in range(T):
        x = np.fft.ifft2(base * np.exp(-2j * np.pi * fx * 0.5 * t)).real
        x = 1 + 0.1 * x / x.std() + 0.02 * g.standard_normal((n, n))       # noise, independent per step
        imgs.append(x)
    pv = series.prior_variance(np.array(imgs), list(range(T)), cfg, max_gap=6, step=32)
    assert list(pv["gaps"]) == [2, 3, 4, 5, 6]
    band = (pv["rho"] > 0.1) & (pv["rho"] < 0.4)
    tot = pv["table"][:, band].sum(1)
    assert np.all(np.diff(tot) > 0)
    C, U = series.prior_variance_at(pv, 9)
    assert C.shape == (64, 64) and U.shape == (64, 64) and np.all(C > 0) and np.all(np.isfinite(C))


def test_snr_flags_finds_the_noisy_steps(capsys):
    # 6 steps of one field; steps 2 and 3 with 20 times the noise: they are the flags, the others the good steps
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    g = np.random.default_rng(2)
    n = 64
    f_ = np.fft.fftfreq(n); k = np.hypot(*np.meshgrid(f_, f_, indexing="ij")); k[0, 0] = 1
    obj = np.fft.ifft2(np.fft.fft2(g.standard_normal((n, n))) * k**-1.5).real
    obj = 1 + 0.1 * obj / obj.std()
    psf = np.zeros((n, n)); psf[0, 0] = 0.4; psf[0, 1] = psf[1, 0] = psf[0, -1] = psf[-1, 0] = 0.15
    img = np.fft.ifft2(np.fft.fft2(obj) * np.fft.fft2(psf)).real
    frames = np.stack([np.stack([img + (0.2 if t in (2, 3) else 0.01) * g.standard_normal((n, n)) for _ in range(5)]) for t in range(6)])
    snr, good, flags = series.snr_flags(frames, cfg)
    assert list(np.flatnonzero(flags)) == [2, 3] and good == [0, 1, 4, 5]
    assert "bad steps: 2 (" in capsys.readouterr().out
    series.snr_flags(frames, cfg, verbose=False)
    assert capsys.readouterr().out == ""
    with pytest.raises(ValueError, match="expected"):
        series.snr_flags(frames[0], cfg)
