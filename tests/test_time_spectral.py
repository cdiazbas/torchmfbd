"""Does the spectral time weight do what it says? series.change_spectrum measures the power of the change between
consecutive steps, P_delta(f); Deconvolution.set_change_spectrum makes the weight of every link s2 / (npix^2 P_delta)
per frequency (at most cap times the configured lambda), and the time solve takes one weight per frequency. Whether it
restores better is measured on series with a truth (exchange/, 2026-12-08), not here."""
import numpy as np
import pytest
import torch
import yaml
import torchmfbd
from torchmfbd import series
from test_time_solver import HERE, _random_system, _dense, _series_fit, dec  # noqa: F401  (dec is a fixture)


def _config(patch=64, apod=8):
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg["images"]["n_pixel"] = patch
    cfg["images"]["apodization_border"] = apod
    return cfg


def _field(n, seed, slope=3.0):
    """A periodic random image with power ~ k^-slope, mean 1, std 0.1."""
    g = np.random.default_rng(seed)
    f = np.fft.fftfreq(n)
    k = np.hypot(*np.meshgrid(f, f, indexing="ij")); k[0, 0] = 1.0
    x = np.fft.ifft2(np.fft.fft2(g.standard_normal((n, n))) * k**(-slope / 2)).real
    return 1.0 + 0.1 * x / x.std()


def test_change_of_a_drifting_image():
    # Each step is the last shifted by delta pixels in x: the fraction of the power that changes is 1 - cos(2 pi f_x
    # delta), on average over the directions pi^2 (f cutoff delta)^2 at low f, so f0 = 1 / (pi cutoff delta)
    cfg = _config()
    cut = series.cutoff_frequency(cfg)
    n, delta, T = 192, 0.4, 4
    base = np.fft.fft2(_field(n, 1))
    fx = np.fft.fftfreq(n)[None, :]
    imgs = np.stack([np.fft.ifft2(base * np.exp(-2j * np.pi * fx * delta * t)).real for t in range(T)])
    cs = series.change_spectrum(imgs, range(T), cfg, step=32)
    assert cs["pairs"] == T - 1
    assert cs["f0"] == pytest.approx(1.0 / (np.pi * cut * delta), rel=0.15)
    assert np.all(np.diff(cs["rho"]) > 0) and np.all(cs["p"] > 0)


def test_change_spectrum_needs_two_consecutive_good_steps():
    cfg = _config()
    imgs = np.stack([_field(96, s) for s in range(4)])
    with pytest.raises(ValueError, match="two consecutive good steps"):
        series.change_spectrum(imgs, [0, 2], cfg)


@pytest.mark.parametrize("M", [2, 3, 6])
def test_weight_per_frequency_matches_dense(dec, M):
    # one weight per frequency: frequency k is the tridiagonal system with every link weighted lam[k]
    S, D, reg = _random_system(2, M, 3, 5, seed=30 + M)
    lam = torch.rand(25, generator=torch.Generator().manual_seed(M), dtype=torch.float64) * 4.0 + 0.05
    out = dec.solve_object_time_evolution_batched(S, D, reg, 0.7, lam)
    for k in range(25):
        y, x = divmod(k, 5)
        for s in range(2):
            ref = _dense(S[s], D[s], reg, 0.7, [float(lam[k])] * (M - 1))
            torch.testing.assert_close(out[s, :, y, x], ref[:, y, x], rtol=1e-9, atol=1e-12)


def test_flat_weight_per_frequency_is_the_scalar(dec):
    S, D, reg = _random_system(2, 5, 3, 6, seed=40)
    flat = dec.solve_object_time_evolution_batched(S, D, reg, 0.7, torch.full((36,), 2.5, dtype=torch.float64))
    torch.testing.assert_close(flat, dec.solve_object_time_evolution_batched(S, D, reg, 0.7, 2.5), rtol=0, atol=0)
    with pytest.raises(ValueError, match="needs 36 values"):
        dec.solve_object_time_evolution_batched(S, D, reg, 0.7, torch.ones(35, dtype=torch.float64))


def _spy(monkeypatch):
    seen = []
    solve = torchmfbd.Deconvolution.solve_object_time_evolution_batched

    def spy(self, S, D, Reg_Space, lambda_s, lambda_t):
        seen.append((lambda_t, self))
        return solve(self, S, D, Reg_Space, lambda_s, lambda_t)

    monkeypatch.setattr(torchmfbd.Deconvolution, "solve_object_time_evolution_batched", spy)
    return seen


def test_fit_takes_the_weight_from_the_change_spectrum(make_synthetic_frames, monkeypatch):
    # The solver gets s2 / (npix^2 P_delta(rho)) per frequency, at most cap times the configured weight, and no SNR rule
    rho = np.array([0.0, 0.5, 1.0, 2.0])
    p = np.array([1e-2, 1e-3, 1e-5, 1e-9])
    seen = _spy(monkeypatch)
    orig = torchmfbd.Deconvolution.add_frames

    def add_frames(self, *a, **k):
        self.set_change_spectrum(rho, p, cap=10.0)
        return orig(self, *a, **k)

    monkeypatch.setattr(torchmfbd.Deconvolution, "add_frames", add_frames)
    _series_fit(make_synthetic_frames, 5e-4, bad_factor=4.0, sigma=0.02, iterations=2, time_extra={"snr_threshold": 12})
    lam, d = seen[-1]
    assert torch.is_tensor(lam) and lam.dim() == 1 and lam.numel() == d.npix**2
    conf = 5e-4 * (64.0 / d.npix)**2 * (5 / 12.0)
    r = d.rho[0].cpu().double().numpy().ravel()
    s2 = 0.02**2 * (1 + 4.0**2 + 3) / 5            # the joint s2: the mean sigma^2 of the 5 steps (one 4 times noisier)
    ref = np.minimum(s2 / (d.npix**2 * np.interp(r, rho, p)), 10.0 * conf)
    np.testing.assert_allclose(lam.cpu().numpy(), ref, rtol=1e-5)
    assert np.any(ref == 10.0 * conf) and np.any(ref < 10.0 * conf)


@pytest.mark.parametrize("rho,p,cap,msg", [([0.0], [1.0], 10, "same length >= 2"), ([0.0, 1.0], [1.0], 10, "same length"),
                                           ([1.0, 0.0], [1.0, 1.0], 10, "increasing"), ([0.0, 1.0], [1.0, 0.0], 10, "> 0"),
                                           ([0.0, 1.0], [1.0, 1.0], 0, "cap must be > 0")])
def test_refused_change_spectra(rho, p, cap, msg):
    d = torchmfbd.Deconvolution(_config())
    with pytest.raises(ValueError, match=msg):
        d.set_change_spectrum(rho, p, cap=cap)


def test_restore_series_passes_the_change_spectrum(monkeypatch):
    cfg = _config(patch=32, apod=4)
    cfg["optimization"]["filter_loss"] = "wiener_time"
    cfg["regularization"] = {"time": {"lambda": 5e-4}}
    cfg.pop("object2", None)
    T, N = 4, 48
    rng = np.random.default_rng(5)
    frames = (1.0 + 0.05 * rng.standard_normal((T, 3, N, N))).astype(np.float32)
    anchors = np.ones((T, N - 12, N - 12), np.float32)
    got = []
    orig = torchmfbd.Deconvolution.set_change_spectrum

    def spy(self, rho, p, cap=10.0):
        got.append((np.asarray(rho).copy(), cap))
        return orig(self, rho, p, cap=cap)

    monkeypatch.setattr(torchmfbd.Deconvolution, "set_change_spectrum", spy)
    cs = dict(rho=np.array([0.0, 1.0, 2.0]), p=np.array([1e-3, 1e-4, 1e-6]), cap=3.0)
    out = series.restore_series(frames, cfg, anchors, np.zeros(T), plan=[(0, 2), (0, 2), (2, 2), (2, 2)], patch=32, stride=16,
                                n_iterations=1, change_spectrum=cs)
    assert len(got) == 2 and all(c == 3.0 for _, c in got)
    assert np.isfinite(out["objects"][0]).all()
