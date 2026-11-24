"""Does a fit started from given modes (modes_in) give the same result whether the sequences are fitted together or in
batches? modes_in holds the modes of every sequence, as Deconvolution.modes; each batch must take its own rows. The
two-step restoration (the PSFs of a wide band frozen for a narrow band: Adam with lr 0, one iteration) relies on it."""
from pathlib import Path
import pytest
import torch
import yaml
import torchmfbd

HERE = Path(__file__).parent


def _fit(frames, sigma, time, simultaneous, modes_in=None):
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg.pop("object2", None)
    if time:
        cfg["optimization"]["filter_loss"] = "wiener_time"
        cfg["regularization"] = {"time": {"lambda": 0.05}}
    if modes_in is not None:
        cfg["annealing"]["type"] = "none"
        cfg["optimization"]["lr_modes"] = 0.0
    torch.manual_seed(0)
    d = torchmfbd.Deconvolution(cfg)
    d.add_frames(frames, sigma=sigma, id_object=0, id_diversity=0, diversity=0.0)
    if modes_in is None:
        d.deconvolve(infer_object=False, optimizer="lbfgs", simultaneous_sequences=simultaneous, n_iterations=3)
    else:
        d.deconvolve(infer_object=False, optimizer="adam", simultaneous_sequences=simultaneous, n_iterations=1, modes_in=modes_in)
    return d


@pytest.mark.parametrize("time", [False, True])
def test_frozen_modes_in_batches(make_synthetic_frames, time):
    # 4 patches (x 3 time steps): the frozen fit in batches of 2 patches gives back the modes it was given and the
    # objects of the frozen fit of all patches at once
    obj, frames = make_synthetic_frames(HERE / "joint.yaml", 12, 5, 0.005, seed=0)
    if time:
        frames, sigma, per = frames.reshape(4, 3, 5, *frames.shape[-2:]), 0.005 * torch.ones(4, 3, 5), 6
    else:
        frames, sigma, per = frames[:4], 0.005 * torch.ones(4, 5), 2
    modes = _fit(frames, sigma, time, 1000).modes.detach().clone()
    whole = _fit(frames, sigma, time, 1000, modes_in=modes)
    batched = _fit(frames, sigma, time, per, modes_in=modes)
    assert torch.equal(batched.modes.cpu(), modes.cpu()), "the frozen modes moved"
    assert torch.allclose(batched.obj[0], whole.obj[0], rtol=0, atol=1e-5 * float(whole.obj[0].abs().max()))


def test_modes_in_of_wrong_size_is_refused(make_synthetic_frames):
    obj, frames = make_synthetic_frames(HERE / "joint.yaml", 4, 5, 0.005, seed=0)
    modes = _fit(frames, 0.005 * torch.ones(4, 5), False, 1000).modes.detach().clone()
    with pytest.raises(ValueError, match="modes_in has 3 sequences"):
        _fit(frames, 0.005 * torch.ones(4, 5), False, 2, modes_in=modes[:3])
