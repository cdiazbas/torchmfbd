"""Does add_anchor put the anchor into the fit as the anchored series of 2026-12 did, and does it help where it should?

The series restored on 2026-12-05 (CHROMIS 2026-05-09, 25 tiles x 50 steps) added the anchor by replacing
Deconvolution.compute_loss with a hook that appended it as one more frame, matching each batch's sequences to their anchors
by a key from the frames' spectra. add_anchor must give the same fit bit for bit, through the same batches; a weight of 0
must leave the static fit as without an anchor; and an exact anchor must bring a fit in bad seeing closer to the truth."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
import torchmfbd
from torchmfbd import util

HERE = Path(__file__).parent


def _cfg(time=False):
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg["optimization"]["half_spectrum"] = False
    cfg.pop("object2", None)
    if time:
        cfg["optimization"]["filter_loss"] = "wiener_time"
        cfg["regularization"] = {"time": {"lambda": 5e-4}}
    return cfg


@pytest.fixture
def series(make_synthetic_frames):
    """3 patches x 3 steps x 5 frames of 32 px, the objects and the frames (s, t, f, n, n)."""
    obj, frames = make_synthetic_frames(_cfg(), 9, 5, 0.01, seed=7, amplitude=1.0)
    return obj.reshape(3, 3, *obj.shape[-2:]), frames.reshape(3, 3, *frames.shape[-3:])


def _hooked_fit(cfg, frames, anchor, weight, simseq, monkeypatch):
    """The fit with the anchor added the way the 2026-12 series did it: compute_loss replaced, the batch's anchors
    found by the key frames_ft[:, 0, 3, 5] of each sequence."""
    d = torchmfbd.Deconvolution(copy.deepcopy(cfg))
    torch.manual_seed(0)
    d.add_frames(frames, id_object=0, id_diversity=0, diversity=0.0)
    L, T = frames.shape[:2]
    ap, _ = util.apodize(anchor.reshape(L * T, 1, *anchor.shape[-2:]), d.window, gradient=d.remove_gradient_apodization)
    Dref = torch.fft.fft2(ap[:, 0], norm="ortho")
    fa, _ = util.apodize(frames.reshape(L * T, *frames.shape[2:]), d.window, gradient=d.remove_gradient_apodization)
    keys = torch.fft.fft2(fa[:, 0], norm="ortho")[:, 3, 5]
    sc = torch.tensor(np.sqrt(np.asarray(weight, dtype=np.float64)).reshape(-1))
    zero = sc == 0
    orig = torchmfbd.Deconvolution.compute_loss

    def hook(self, frames_ft, otf, sigma, type_filter='tophat', pars_s0=None, pars_s2=None, jitter=None):
        pd = torch.fft.ifft2(self.psf_diffraction_ft[0]).real.to(otf[0].device); pd = pd / pd.sum(dim=(-1, -2), keepdim=True)
        Sd = torch.fft.fft2(pd, norm="ortho").to(otf[0].dtype).reshape(1, 1, *otf[0].shape[-2:]).expand(otf[0].shape[0], 1, *otf[0].shape[-2:])
        kb = frames_ft[0][:, 0, 3, 5].detach()
        idx = (kb[:, None] - keys[None, :]).abs().argmin(dim=1)
        D, s, z = Dref[idx], sc[idx], zero[idx]
        D = D.to(frames_ft[0].device, frames_ft[0].dtype)
        s = s.to(frames_ft[0].device, otf[0].real.dtype)
        D = D * s[:, None, None]; Sd = Sd * s[:, None, None, None]
        if bool(z.any()):
            D = D.clone(); D[z, 0, 0] = frames_ft[0][z, :, 0, 0].mean(dim=1)
        F = [torch.cat([frames_ft[0], D[:, None]], dim=1)]; Ot = [torch.cat([otf[0], Sd], dim=1)]
        sg = [torch.cat([sigma[0], sigma[0].mean(dim=1, keepdim=True)], dim=1)]
        return orig(self, F, Ot, sg, type_filter=type_filter, pars_s0=pars_s0, pars_s2=pars_s2, jitter=jitter)

    monkeypatch.setattr(torchmfbd.Deconvolution, "compute_loss", hook)
    d.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=simseq, n_iterations=4)
    monkeypatch.undo()
    return d


def _anchored_fit(cfg, frames, anchor, weight, simseq):
    d = torchmfbd.Deconvolution(copy.deepcopy(cfg))
    torch.manual_seed(0)
    d.add_frames(frames, id_object=0, id_diversity=0, diversity=0.0)
    d.add_anchor(anchor, weight=weight)
    d.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=simseq, n_iterations=4)
    return d


@pytest.mark.parametrize("simseq", [9, 6, 3])
def test_same_fit_as_the_series_hook(series, monkeypatch, simseq):
    # Time series, weights 30 / 0 / 1 mixed inside a window, the batches cut after 2, 1 or no patch
    obj, frames = series
    anchor = obj / obj.mean(dim=(-1, -2), keepdim=True)
    weight = np.array([[30.0, 0.0, 30.0], [1.0, 30.0, 0.0], [0.0, 0.0, 30.0]])
    cfg = _cfg(time=True)
    a = _hooked_fit(cfg, frames, anchor, weight, simseq, monkeypatch)
    b = _anchored_fit(cfg, frames, anchor, weight, simseq)
    assert torch.equal(a.modes, b.modes)
    assert torch.equal(a.obj[0], b.obj[0])


def test_weight_zero_adds_nothing_to_the_gradient(series):
    # Without time and with one noise for all frames, the frame of weight 0 adds only a constant (its k = 0 term) to
    # the loss: the gradient with respect to the modes is that without an anchor, to float32 rounding (6.5e-9 on
    # 2026-12-06). With estimated noises that differ between frames, its noise (the frames' mean sigma) moves the
    # batch's mean sigma^2 a little: the gradient changed by up to 0.7 % on these bursts. The fit itself is compared nowhere: a few LBFGS iterations on these
    # bursts amplify any rounding (frames perturbed by 1e-6 moved the modes by up to 1.6 rad, 2026-12-06)
    obj, frames = series
    fr = frames.reshape(9, *frames.shape[2:])
    d = torchmfbd.Deconvolution(_cfg()); torch.manual_seed(0)
    d.add_frames(fr, sigma=0.01 * torch.ones(9, 5), id_object=0, id_diversity=0, diversity=0.0)
    d.add_anchor(obj.reshape(9, *obj.shape[-2:]), weight=0.0)
    d.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=9, n_iterations=1)
    modes = (0.3 * torch.randn(9, 5, d.n_modes, generator=torch.Generator().manual_seed(2))).requires_grad_()
    grads, losses = [], []
    for anchored in (False, True):
        d._anchor_batch = {0: (d.anchor_ft[0][0], d.anchor_ft[0][1], d.anchor_ft[0][2])} if anchored else None
        _, otf = d.compute_psfs(modes, [torch.zeros(9, 5)])
        loss = d.compute_loss(d.frames_ft, otf, d.sigma)[-1]
        grads.append(torch.autograd.grad(loss, modes)[0]); losses.append(float(loss))
    d._anchor_batch = None
    torch.testing.assert_close(grads[1], grads[0], rtol=1e-4, atol=1e-8)
    assert losses[1] != losses[0]


def test_exact_anchor_helps_in_bad_seeing(make_synthetic_frames, object_error):
    # Strong seeing and noise: the true object as anchor, counted as 30 frames, brings the restored object closer to
    # the truth than the frames alone
    cfg = _cfg()
    obj, frames = make_synthetic_frames(cfg, 4, 5, 0.03, seed=11, amplitude=2.5)
    errs = []
    for w in (None, 30.0):
        d = torchmfbd.Deconvolution(copy.deepcopy(cfg)); torch.manual_seed(0)
        d.add_frames(frames, id_object=0, id_diversity=0, diversity=0.0)
        if w is not None:
            d.add_anchor(obj / obj.mean(dim=(-1, -2), keepdim=True), weight=w)
        d.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=4, n_iterations=10)
        errs.append(float(object_error(d, obj, frames)[0].mean()))
    assert errs[1] < 0.8 * errs[0], f"object error {errs[0]:.4f} without the anchor, {errs[1]:.4f} with it"


def test_refused_inputs(series):
    obj, frames = series
    d = torchmfbd.Deconvolution(_cfg(time=True))
    with pytest.raises(ValueError, match="add_frames before"):
        d.add_anchor(obj, 1.0)
    d.add_frames(frames, id_object=0, id_diversity=0, diversity=0.0)
    with pytest.raises(ValueError, match="expected"):
        d.add_anchor(obj[:2], 1.0)
    with pytest.raises(ValueError, match="weight"):
        d.add_anchor(obj, -1.0)
    with pytest.raises(ValueError, match="weight"):
        d.add_anchor(obj, np.ones(5))
    bad = obj.clone(); bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="not finite"):
        d.add_anchor(bad, 1.0)
    d.add_anchor(obj, 1.0)
    with pytest.raises(NotImplementedError, match="infer_object"):
        d.deconvolve(infer_object=True, optimizer="adam", simultaneous_sequences=9, n_iterations=1)


def test_object_gain_is_the_filter_of_the_result(series):
    # The gain kept by deconvolve is the filter of the restored object: 1 at k = 0, within [0, 1], 0 beyond the
    # diffraction mask; per sequence, and per sequence and step with time
    obj, frames = series
    for time in (False, True):
        cfg = _cfg(time=time)
        d = torchmfbd.Deconvolution(cfg); torch.manual_seed(0)
        d.add_frames(frames if time else frames.reshape(9, *frames.shape[2:]), id_object=0, id_diversity=0, diversity=0.0)
        d.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=9, n_iterations=2)
        g = d.object_gain[0]
        assert g.shape == d.obj[0].shape
        g = g.reshape(-1, *g.shape[-2:])
        assert torch.allclose(g[:, 0, 0], torch.ones(9))
        assert float(g.min()) >= 0.0 and float(g.max()) <= 1.0 + 1e-5
        assert float(g[:, d.mask_diffraction_th[0].cpu() == 0].abs().max()) == 0.0


def test_transfer_of_the_diffraction_otf_is_the_default(series):
    # The transfer argument with the diffraction OTF (normalised to 1 at k = 0) gives the loss of the default
    obj, frames = series
    fr = frames.reshape(9, *frames.shape[2:])
    d0 = torchmfbd.Deconvolution(_cfg()); d0.add_frames(fr, id_object=0, id_diversity=0, diversity=0.0)
    d0.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=9, n_iterations=1)
    pd = torch.fft.ifft2(d0.psf_diffraction_ft[0]).real.cpu(); pd = pd / pd.sum()
    Sd = torch.fft.fft2(pd)
    assert float(Sd.imag.abs().max()) < 1e-5
    modes = 0.3 * torch.randn(9, 5, d0.n_modes, generator=torch.Generator().manual_seed(2))
    losses = []
    for tr in (None, (Sd.real / Sd.real[0, 0]).clamp(min=0)[None].expand(9, -1, -1)):
        d = torchmfbd.Deconvolution(_cfg()); torch.manual_seed(0)
        d.add_frames(fr, id_object=0, id_diversity=0, diversity=0.0)
        d.add_anchor(obj.reshape(9, *obj.shape[-2:]), weight=30.0, transfer=tr)
        d.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=9, n_iterations=1)
        d._anchor_batch = {0: tuple(d.anchor_ft[0])}
        _, otf = d.compute_psfs(modes, [torch.zeros(9, 5)])
        losses.append(float(d.compute_loss(d.frames_ft, otf, d.sigma)[-1]))
        d._anchor_batch = None
    assert losses[1] == pytest.approx(losses[0], rel=1e-5)


def test_a_restored_anchor_needs_its_transfer(make_synthetic_frames, object_error):
    # One Sun seen in good seeing and in bad: the usual restoration of the good burst, the anchor of the bad one, is
    # the object times its filter. Seen through that gain (object_gain) the bad burst's object comes closer to the
    # truth than seen through the diffraction OTF, which pulls towards anchor / S_d and PSFs too strong (2026-12-08,
    # seeds 11-13 and two seeings of the anchor: lower error in 6 of 6, fitted MTF at 2-7 cycles 0.91-1.00 of the
    # true one against 0.85-0.97; this seed 0.0917 against 0.0997)
    cfg = _cfg()
    obj, good = make_synthetic_frames(cfg, 8, 5, 0.03, seed=11, amplitude=0.8)
    dec = torchmfbd.Deconvolution(copy.deepcopy(cfg)); dec.n_o = 1; dec.init_frame_diversity = [[0]]; dec._define_basis()
    g = torch.Generator().manual_seed(111)
    modes = 2.5 * torch.randn(8, 5, dec.n_modes, generator=g) / torch.sqrt(torch.arange(dec.n_modes) + 1.0)
    modes[:, :, 0:2] = 0.0
    psf, _ = dec.compute_psfs(modes, [torch.zeros(8, 5)])
    bad = torch.fft.ifft2(torch.fft.fft2(obj)[:, None] * torch.fft.fft2(psf[0])).real + 0.03 * torch.randn(8, 5, *obj.shape[-2:], generator=g)
    dg = torchmfbd.Deconvolution(copy.deepcopy(cfg)); torch.manual_seed(0)
    dg.add_frames(good, id_object=0, id_diversity=0, diversity=0.0)
    dg.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=8, n_iterations=10)
    anchor = dg.obj[0].cpu() / dg.obj[0].cpu().mean(dim=(-1, -2), keepdim=True)
    errs = []
    for tr in (None, dg.object_gain[0]):
        d = torchmfbd.Deconvolution(copy.deepcopy(cfg)); torch.manual_seed(0)
        d.add_frames(bad, id_object=0, id_diversity=0, diversity=0.0)
        d.add_anchor(anchor, weight=30.0, transfer=tr)
        d.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=8, n_iterations=10)
        errs.append(float(object_error(d, obj, bad)[0].mean()))
    assert errs[1] < 0.95 * errs[0], f"object error {errs[0]:.4f} through the diffraction OTF, {errs[1]:.4f} through the gain"


def test_refused_transfers(series):
    obj, frames = series
    d = torchmfbd.Deconvolution(_cfg(time=True))
    d.add_frames(frames, id_object=0, id_diversity=0, diversity=0.0)
    with pytest.raises(ValueError, match="transfer of shape"):
        d.add_anchor(obj, 1.0, transfer=torch.ones(3, 3, 8, 8))
    with pytest.raises(ValueError, match="transfer: finite"):
        d.add_anchor(obj, 1.0, transfer=-torch.ones_like(obj))
