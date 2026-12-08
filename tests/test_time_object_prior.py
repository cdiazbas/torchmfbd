"""Does regularization.time.object_prior do what it says? With it, the time path regularises the solve with s2/s_u (as
tophat does) and adds |O|^2/s_u to the loss (as the wiener loss has it); without it, nothing changes. Whether it restores
better is measured on series (exchange/, 2026-12-08), not here."""
import pytest
import torch
import yaml
import torchmfbd
from test_time_solver import HERE, _series_fit


def test_off_is_the_default(make_synthetic_frames):
    e0, _ = _series_fit(make_synthetic_frames, 5e-4, bad_factor=4.0, sigma=0.02, iterations=3)
    e1, _ = _series_fit(make_synthetic_frames, 5e-4, bad_factor=4.0, sigma=0.02, iterations=3, time_extra={"object_prior": False})
    torch.testing.assert_close(e0, e1, rtol=0, atol=0)


def test_the_solve_gets_s2_over_s_u(make_synthetic_frames, monkeypatch):
    seen = []
    solve = torchmfbd.Deconvolution.solve_object_time_evolution_batched

    def spy(self, S, D, Reg_Space, lambda_s, lambda_t):
        seen.append((Reg_Space.detach().clone() if torch.is_tensor(Reg_Space) else Reg_Space, lambda_s))
        return solve(self, S, D, Reg_Space, lambda_s, lambda_t)

    monkeypatch.setattr(torchmfbd.Deconvolution, "solve_object_time_evolution_batched", spy)
    _series_fit(make_synthetic_frames, 5e-4, bad_factor=4.0, sigma=0.02, iterations=2)
    assert all(float(torch.as_tensor(r).abs().max()) == 0.0 and ls == 0.0 for r, ls in seen)     # scharmer: no spatial term
    seen.clear()
    e_on, _ = _series_fit(make_synthetic_frames, 5e-4, bad_factor=4.0, sigma=0.02, iterations=2, time_extra={"object_prior": True})
    assert seen and all(ls == 1.0 and float(torch.as_tensor(r).min()) > 0 for r, ls in seen)
    e_off, _ = _series_fit(make_synthetic_frames, 5e-4, bad_factor=4.0, sigma=0.02, iterations=2)
    assert not torch.equal(e_on, e_off)


@pytest.mark.parametrize("value,filter_loss,msg", [("yes", "wiener_time", "true or false"), (True, "wiener_time_contrast", "needs filter_loss wiener_time")])
def test_refused(value, filter_loss, msg):
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg["optimization"]["filter_loss"] = filter_loss
    cfg["regularization"] = {"time": {"lambda": 5e-4, "object_prior": value}}
    d = torchmfbd.Deconvolution(cfg)
    with pytest.raises(ValueError, match=msg):
        d.set_regularizations()                  # read when the fit starts (deconvolve)
