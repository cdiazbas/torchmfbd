"""What the merge of the original's Kolmogorov mode regularization (607e01f) must keep: the old VAE model name still
works, psf.regularization is validated where it is configured, and a KL fit with the regularization runs, stays finite
and pulls the modes toward the Kolmogorov variances (smaller coefficients than the same fit without it)."""
import copy
from pathlib import Path
import pytest
import torch
import yaml
import torchmfbd
from torchmfbd import configuration

HERE = Path(__file__).parent


def _cfg():
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg.pop("object2", None)
    return cfg


def test_vae_alias():
    cfg = _cfg(); cfg["psf"]["model"] = "vae"
    assert configuration._check_config(cfg)["psf"]["model"] == "nonlinear_vae"


@pytest.mark.parametrize("reg, model, message", [
    ({"lambda": 1.0, "r0_estimation_modes": [4, 20], "apply_after_mode": 40}, "zernike", "kl PSF model"),
    ({"lambda": 1.0}, "kl", "r0_estimation_modes"),
])
def test_regularization_validated(reg, model, message):
    cfg = _cfg(); cfg["psf"]["model"] = model; cfg["psf"]["regularization"] = reg
    with pytest.raises(ValueError, match=message):
        configuration._check_config(cfg)


def test_regularization_runs_and_shrinks_modes(make_synthetic_frames):
    obj, frames = make_synthetic_frames(HERE / "joint.yaml", 2, 6, 0.01, seed=1)
    out = {}
    for name, reg in (("none", "none"), ("kolmogorov", {"lambda": 1.0, "r0_estimation_modes": [4, 20], "apply_after_mode": 20})):
        cfg = _cfg(); cfg["psf"]["regularization"] = copy.deepcopy(reg)
        torch.manual_seed(0)
        d = torchmfbd.Deconvolution(cfg)
        d.add_frames(frames, sigma=0.01 * torch.ones(2, 6), id_object=0, id_diversity=0, diversity=0.0)
        d.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=2, n_iterations=6)
        m = d.modes.detach()
        assert torch.isfinite(m).all() and float(m.abs().max()) > 0
        if name == "kolmogorov":
            assert d.mode_regularization and torch.isfinite(d.s)
        out[name] = float(m[..., 2:].pow(2).mean())
    assert out["kolmogorov"] < out["none"]
