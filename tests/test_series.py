"""Do the pieces of torchmfbd.series do what they say on images where the answer is known?

The same functions reproduce, bit for bit, the anchors, gate and weights of the anchored series restored on 2026-12-05
(checked on the CHROMIS data, which this suite does not have). Here: a dead cluster is filled and nothing
else moves; the sharpest frames are chosen; the anchor of a step between two good steps of a moving pattern sits where
the pattern was at that time; the gate is 1 for an anchor equal to the step and above 1 for a sharper one; a step that
lost contrast departs from the blend of its neighbours and is the one flagged; the hybrid changes the flagged steps only."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from scipy.ndimage import gaussian_filter, shift as nshift
import torchmfbd
from torchmfbd import series

HERE = Path(__file__).parent


def _scene(n=96, seed=0):
    g = np.random.default_rng(seed)
    return 1.0 + 0.2 * gaussian_filter(g.standard_normal((n, n)), 3, mode="wrap") / 0.05


def test_fill_dead_pixels():
    x = np.stack([_scene(seed=s) for s in range(4)]).astype(np.float32)
    x[:, 40:46, 50:55] = 0.0                      # a cluster dead in every frame
    x[1, 10, 10] = 0.0                            # zero in one frame only: data, left alone
    y, mask, n = series.fill_dead_pixels(x)
    assert n == 1
    assert mask[40:46, 50:55].all() and not mask[10, 10]
    assert np.all(y[:, ~mask] == x[:, ~mask])
    assert np.all(np.abs(y[:, 40:46, 50:55] - 1.0) < 0.5)
    clean = np.stack([_scene(seed=s) for s in range(2)]).astype(np.float32)
    assert series.fill_dead_pixels(clean)[2] == 0


def test_select_frames():
    sharp = _scene(seed=1)
    frames = np.stack([gaussian_filter(sharp, s) for s in (3.0, 0.5, 2.0, 1.0)])
    sel_frames, sel = series.select_frames(frames, 2)
    assert list(sel) == [1, 3]
    assert np.array_equal(sel_frames, frames[[1, 3]])


def test_good_steps():
    sharp = _scene(seed=2)
    images = np.stack([gaussian_filter(sharp, s) for s in (0.5, 3.0, 0.7, 4.0, 1.0)])
    good, con = series.good_steps(images)
    assert good == [0, 2]
    assert con[0] > con[2] > con[4] > con[1] > con[3]


def test_blend_follows_the_motion():
    # A pattern moving 1 px per step along x: the good steps 0 and 4 make the anchor of step 2, which must sit where
    # the pattern is at step 2, closer to it than either source; steps after the last good one take it unmoved
    base = _scene(n=128, seed=3)
    images = np.stack([nshift(base, (0, t), mode="wrap", order=3) for t in range(6)])
    crop = (slice(16, 112), slice(16, 112))
    anchors, info = series.blend_anchors(images, [0, 4], crop=crop)
    assert anchors.shape == (6, 96, 96) and anchors.dtype == np.float32
    truth = images[2][crop] / images[2][crop].mean()
    err = lambda a: float(np.sqrt(np.mean((a - truth) ** 2)))
    src = [images[s][crop] / images[s][crop].mean() for s in (0, 4)]
    assert err(anchors[2]) < 0.35 * min(err(s) for s in src)
    assert (info["src_b"][2], info["src_a"][2], info["one_sided"][2]) == (0, 4, False)
    assert info["one_sided"][5] and info["src_b"][5] == 4 and info["src_a"][5] == -1
    np.testing.assert_allclose(anchors[5], (images[4][crop] / images[4][crop].mean()).astype(np.float32))
    with pytest.raises(ValueError, match="good step"):
        series.blend_anchors(images, [])


def test_gate_and_weights():
    sharp = _scene(n=300, seed=4)
    soft = gaussian_filter(sharp, 2.0)
    cutoff = 0.25
    g = series.anchor_gate(np.stack([soft, sharp]), np.stack([soft, soft]), cutoff)
    assert g[0] == pytest.approx(1.0)
    assert g[1] > 1.1                              # 1.24 for this blur (2026-12-06)
    np.testing.assert_array_equal(series.anchor_weights([0.5, 0.88, 1.2]), [0.0, 30.0, 30.0])
    np.testing.assert_array_equal(series.anchor_weights([0.5, 1.2], threshold=1.0, weight=12.0), [0.0, 12.0])


def test_cutoff_frequency():
    cfg = dict(object1=dict(wavelength=3950.0), telescope=dict(diameter=97.0), images=dict(pix_size=0.035416))
    assert series.cutoff_frequency(cfg) == pytest.approx(0.035416 / (3950e-10 / 0.97 * 206265.0), rel=1e-12)


def test_restore_series_runs_the_windows_with_anchors(monkeypatch):
    # A tiny series through restore_series: every window is fitted once, with the anchor of each of its steps, and the
    # objects are put together from the window of each step
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg["optimization"]["filter_loss"] = "wiener_time"
    cfg["regularization"] = {"time": {"lambda": 5e-4}}
    cfg.pop("object2", None)
    T, N, patch = 4, 48, 32
    rng = np.random.default_rng(5)
    frames = (1.0 + 0.05 * rng.standard_normal((T, 3, N, N))).astype(np.float32)
    anchors = np.ones((T, N - 12, N - 12), np.float32)
    seen = []
    add = torchmfbd.Deconvolution.add_anchor

    def spy(self, anchor, weight=1.0, id_object=0, transfer=None):
        seen.append((tuple(anchor.shape), np.array(weight).copy(), transfer))
        return add(self, anchor, weight=weight, id_object=id_object, transfer=transfer)

    monkeypatch.setattr(torchmfbd.Deconvolution, "add_anchor", spy)
    plan = [(0, 2), (0, 2), (2, 2), (2, 2)]
    out = series.restore_series(frames, cfg, anchors, [30.0, 0.0, 30.0, 30.0], plan=plan, patch=patch, stride=16,
                                simultaneous_sequences=100, n_iterations=1)
    assert len(seen) == 2
    assert seen[0][0][1] == 2 and np.array_equal(seen[0][1][0], [30.0, 0.0])
    assert out["objects"][0].shape == (T, N - 12, N - 12)
    assert np.isfinite(out["objects"][0]).all()
    assert seen[0][2] is None
    with pytest.raises(ValueError, match="anchors of shape"):
        series.restore_series(frames, cfg, anchors[:, :10], np.ones(T), plan=plan, patch=patch, stride=16)
    # With the transfers of the anchors, each window gets those of its steps
    L = seen[0][0][0]
    tr = np.stack([np.full((L, patch, patch), 0.1 * (t + 1), np.float32) for t in range(T)])
    seen.clear()
    series.restore_series(frames, cfg, anchors, [30.0, 0.0, 30.0, 30.0], plan=plan, patch=patch, stride=16,
                          simultaneous_sequences=100, n_iterations=1, transfers=tr)
    assert seen[1][2].shape == (L, 2, patch, patch)
    assert np.allclose(seen[1][2][:, 0], 0.3) and np.allclose(seen[1][2][:, 1], 0.4)
    with pytest.raises(ValueError, match="transfers of shape"):
        series.restore_series(frames, cfg, anchors, np.ones(T), plan=plan, patch=patch, stride=16, transfers=tr[:, :1])


def test_blend_transfers_blends_as_the_anchors():
    g = np.stack([np.full((2, 4, 4), v, np.float32) for v in (1.0, 2.0, 3.0, 4.0)])
    info = dict(src_b=[-1, 0, 0, 2], src_a=[1, 2, 2, -1], f=[0.0, 0.5, 0.25, 0.0])
    out = series.blend_transfers(g, info)
    assert np.allclose(out[:, 0, 0, 0], [2.0, 2.0, 1.5, 3.0])
    with pytest.raises(ValueError, match="either side"):
        series.blend_transfers(g, dict(src_b=[-1], src_a=[-1], f=[0.0]))


def _drifting(n_t=7, n=128, bad=(3,), seed=0):
    base = _scene(n=n + 2 * n_t, seed=seed)
    imgs = np.stack([base[n_t:n_t + n, n_t + t:n_t + t + n] for t in range(n_t)])   # 1 px per step
    for t in bad:                                                                    # a bad step keeps 30 % of the contrast
        imgs[t] = 1.0 + 0.3 * (imgs[t] - 1.0)
    return imgs


def test_departure_flags_the_soft_step_only():
    imgs = _drifting()
    good = [0, 1, 2, 4, 5, 6]
    d = series.departure(imgs, good, cutoff=1.0)
    assert np.isnan(d[0]) and np.isnan(d[6])                 # one good neighbour only: not judged
    assert d[3] > 0.3 and np.nanmax(d[[1, 2, 4, 5]]) < 0.05  # (1 - 0.3)^2 = 0.49 against the motion's residual
    flags, thr = series.flag_steps(d, good)                  # the 95th percentile of 4 good steps: the worst one is above
    assert flags[3] and flags[[1, 2, 4, 5]].sum() == 1 and not flags[[0, 6]].any()
    assert thr == pytest.approx(np.percentile(d[[1, 2, 4, 5]], 95))
    assert series.flag_steps(d, good, threshold=0.1)[0].tolist() == [False, False, False, True, False, False, False]
    kept, thr_k = series.flag_steps(d, good, keep=good)          # the good steps are never flagged; same threshold
    assert kept.tolist() == [False, False, False, True, False, False, False] and thr_k == thr
    assert not series.flag_steps(d, good, threshold=0.1, keep=[3])[0].any()
    assert series.flag_steps(d, good, threshold=1.0)[0].sum() == 0
    with pytest.raises(ValueError):
        series.flag_steps(d, [0, 6])


def test_band_mix_takes_each_band_from_its_side():
    a, b = _scene(seed=3), _scene(seed=4)
    assert np.allclose(series.band_mix(a, b, 0.5, table=()), a)
    assert np.allclose(series.band_mix(a, b, 0.5, table=((0.0, 10.0, 0.0),)), b)
    m = series.band_mix(a, b, 0.5, table=((0.0, 0.2, 0.0),))     # below 0.1 c/px from b, above from a
    rho = np.hypot(*np.meshgrid(np.fft.fftfreq(96), np.fft.fftfreq(96), indexing="ij")) / 0.5
    F, Fa, Fb = np.fft.fft2(m), np.fft.fft2(a), np.fft.fft2(b)
    assert np.allclose(F[rho < 0.2], Fb[rho < 0.2]) and np.allclose(F[rho >= 0.2], Fa[rho >= 0.2])
    with pytest.raises(ValueError):
        series.band_mix(a, b[:-1], 0.5)


def test_hybrid_changes_only_the_flagged_steps():
    usual = _drifting(bad=(3,)) * 3.0                            # a level of its own
    anchored = _drifting(bad=(), seed=0) * 2.0                   # sharp, at another level
    flags = np.array([0, 0, 0, 1, 0, 0, 0], bool)
    good = [0, 1, 2, 4, 5, 6]
    wb = series.hybrid(usual, anchored, flags, good)
    assert np.array_equal(wb[~flags], usual[~flags].astype(np.float64))
    assert np.allclose(wb[3], anchored[3] / anchored[3].mean() * usual[3].mean())   # the usual step's level
    nb = series.hybrid(usual, anchored, flags, good, cutoff=1.0)
    assert np.array_equal(nb[~flags], usual[~flags].astype(np.float64))
    blend = series.blend_anchors(anchored, good)[0][3]
    assert np.allclose(nb[3], series.band_mix(anchored[3] / anchored[3].mean(), blend, 1.0) * usual[3].mean())
    assert np.array_equal(series.hybrid(usual, anchored, np.zeros(7, bool), good), usual.astype(np.float64))


def test_noise_whitening_flattens_coloured_noise_and_undoes_itself():
    # Frames of a flat object with low-passed noise: whitened, the noise power is flat in band; undo inverts apply
    rng = np.random.default_rng(2)
    n, cutoff = 96, 0.4
    rho = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")) / cutoff
    colour = 1.0 / (1.0 + (rho / 0.5) ** 4)                       # noise power falls past half the cutoff
    noise = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((40, n, n))) * np.sqrt(colour)))
    frames = (1.0 + 0.01 * noise).astype(np.float32)
    wh = series.NoiseWhitening(frames, cutoff)
    w = np.outer(np.hanning(n), np.hanning(n))
    x = wh.apply(frames).astype(np.float64)
    p = (np.abs(np.fft.fft2((x - x.mean(axis=0)) * w)) ** 2).mean(axis=0)
    band = lambda lo, hi: p[(rho >= lo) & (rho < hi)].mean()
    raw = (np.abs(np.fft.fft2((frames - frames.mean(axis=0)) * w)) ** 2).mean(axis=0)
    assert raw[(rho >= 0.8) & (rho < 1.0)].mean() / raw[(rho >= 0.2) & (rho < 0.3)].mean() < 0.3    # coloured before
    assert 0.85 < band(0.8, 1.0) / band(0.2, 0.3) < 1.15                                              # flat after
    assert np.allclose(wh.filter((n, n))[rho < 0.2], 1.0)
    img = _scene(n=84, seed=7)
    assert np.allclose(wh.undo(wh.apply(img[None])[0]), img, atol=1e-5)                              # any grid
    with pytest.raises(ValueError):
        series.NoiseWhitening(frames[0], cutoff)


def test_narrowband_object_restores_with_the_wide_band_psfs(monkeypatch):
    # The narrow band is restored with the modes of the wide-band fit times the wavelength ratio, the modes fixed
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg["optimization"]["filter_loss"] = "wiener"
    cfg["object2"]["wavelength"] = 8000.0
    N, patch = 48, 32
    rng = np.random.default_rng(3)
    wb = (1.0 + 0.05 * rng.standard_normal((3, N, N))).astype(np.float32)
    nb = (1.0 + 0.05 * rng.standard_normal((3, N, N))).astype(np.float32)
    calls = []
    dec = torchmfbd.Deconvolution.deconvolve

    def spy(self, *a, **kw):
        calls.append(dict(lr_modes=self.config["optimization"]["lr_modes"], modes_in=kw.get("modes_in")))
        return dec(self, *a, **kw)

    monkeypatch.setattr(torchmfbd.Deconvolution, "deconvolve", spy)
    wh = series.NoiseWhitening(nb, 0.3)
    out = series.narrowband_object(wb, nb, cfg, anchor=np.ones((N - 12, N - 12)), patch=patch, stride=16, n_iterations=1,
                                   simultaneous_sequences=100, whitening=wh)
    assert len(calls) == 2 and calls[1]["lr_modes"] == 0.0
    assert torch.allclose(calls[1]["modes_in"], out["modes"] * (8542.0 / 8000.0))
    assert out["object"].shape == (N - 12, N - 12) and np.isfinite(out["object"]).all()
    assert out["wb_object"].shape == (N - 12, N - 12)
    with pytest.raises(ValueError, match="anchor of shape"):
        series.narrowband_object(wb, nb, cfg, anchor=np.ones((10, 10)), patch=patch, stride=16, n_iterations=1)
    with pytest.raises(ValueError, match="object2"):
        series.narrowband_object(wb, nb, {k: v for k, v in cfg.items() if k != "object2"}, patch=patch, stride=16)


def test_drop_far_anchors_only_at_good_steps_anchored_from_afar():
    # good 0, 1, 5, 9: step 5 is anchored on 1 and 9 (4 steps away on both sides), step 9 on 5 alone (4 back); steps
    # 0 and 1 on each other; the bad steps 2-4 and 6-8 keep their anchors whatever their distance
    good = [0, 1, 5, 9]
    info = dict(src_b=[-1, 0, 1, 1, 1, 1, 5, 5, 5, 5], src_a=[1, 5, 5, 5, 5, 9, 9, 9, 9, -1])
    w = np.full(10, 30.0)
    out = series.drop_far_anchors(w, good, info)
    assert list(np.flatnonzero(out == 0)) == [5, 9]
    assert np.all(w == 30.0)                                                    # the input is not changed
    assert list(np.flatnonzero(series.drop_far_anchors(w, good, info, max_distance=4) == 0)) == []


def test_narrowband_object_with_a_tight_prior_gives_its_mean():
    # a prior far tighter than the frames: the narrow-band object is the prior's mean (through the patches and the diffraction mask)
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg["optimization"]["filter_loss"] = "wiener"
    cfg["optimization"]["half_spectrum"] = False
    N, patch = 48, 32
    rng = np.random.default_rng(4)
    wb = (1.0 + 0.05 * rng.standard_normal((3, N, N))).astype(np.float32)
    nb = (1.0 + 0.05 * rng.standard_normal((3, N, N))).astype(np.float32)
    mean = _scene(n=N - 12, seed=11)
    kw = dict(patch=patch, stride=16, n_iterations=1, simultaneous_sequences=100)
    plain = series.narrowband_object(wb, nb, cfg, **kw)["object"]
    tight = series.narrowband_object(wb, nb, cfg, prior_mean=mean, prior_variance=np.full((patch, patch), 1e-12), **kw)["object"]
    c = lambda a, b: np.corrcoef(a[8:-8, 8:-8].ravel(), b[8:-8, 8:-8].ravel())[0, 1]
    assert c(tight, mean) > 0.95 > c(plain, mean)
    with pytest.raises(ValueError, match="prior_mean of shape"):
        series.narrowband_object(wb, nb, cfg, prior_mean=np.ones((10, 10)), prior_variance=np.ones((patch, patch)), **kw)
    with pytest.raises(ValueError, match="prior_variance"):
        series.narrowband_object(wb, nb, cfg, prior_mean=mean, **kw)


def test_psf_error_by_snr():
    snr = np.array([20.0, 18.0, 2.0, 0.7, 6.9, 21.0, 19.0])
    r = series.psf_error_by_snr(snr)
    assert list(r) == [0.0, 0.0, 10.0, 10.0, 0.0, 0.0, 0.0]          # 0.25 x median 19 = 4.75
    assert list(series.psf_error_by_snr(snr, ratio=0.5, value=3.0)) == [0.0, 0.0, 3.0, 3.0, 3.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        series.psf_error_by_snr(snr[None])
