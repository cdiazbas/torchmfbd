"""optimization.reset_on_anneal: the optimizer forgets its memory (LBFGS's curvature pairs and step scale, Adam's moments)
when the annealing changes the number of active modes, and only then. Adam's and AdamW's moments are never cleared. With it off the fit is the one of the code before
the key existed: util.reset_optimizer is never called. util.reset_optimizer leaves an optimizer that
steps exactly as a new one of the same class and settings on the same parameters, and a scheduler bound to it keeps
stepping it. With 'collapse' (the default) LBFGS's memory is cleared only when its step scale fell below 1e-3 of its value at the
previous change; a fit whose step scale never collapses is then the fit with the option off, bit for bit."""
import copy
from pathlib import Path
import pytest
import torch
import yaml
import torchmfbd
from torchmfbd import configuration, util

HERE = Path(__file__).parent


def _cfg(reset=None, scheduler=None):
    with open(HERE / "joint.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["optimization"]["gpu"] = -1
    cfg.pop("object2", None)
    if reset is not None:
        cfg["optimization"]["reset_on_anneal"] = reset
    if scheduler is not None:
        cfg["optimization"]["scheduler"] = scheduler
    return cfg


def _fit(frames, cfg, optimizer="lbfgs", n_iterations=8):
    torch.manual_seed(0)
    d = torchmfbd.Deconvolution(copy.deepcopy(cfg))
    d.add_frames(frames, sigma=0.005 * torch.ones(frames.shape[0], frames.shape[1]), id_object=0, id_diversity=0, diversity=0.0)
    d.deconvolve(infer_object=False, optimizer=optimizer, simultaneous_sequences=1000, n_iterations=n_iterations)
    return d


@pytest.fixture
def frames(make_synthetic_frames):
    return make_synthetic_frames(HERE / "joint.yaml", 3, 6, 0.005, seed=3, amplitude=0.8)[1]


@pytest.fixture
def record(monkeypatch):
    """Counts the optimizer steps and records, at each reset, how many steps came before it."""
    log = dict(steps=0, resets=[], optimizers=[])
    for cls in (torch.optim.LBFGS, torch.optim.Adam):
        step = cls.step

        def counted(self, *a, _step=step, **kw):
            log["steps"] += 1
            log["optimizers"].append(self)
            return _step(self, *a, **kw)
        monkeypatch.setattr(cls, "step", counted)
    reset = util.reset_optimizer

    def recorded(opt):
        log["resets"].append(log["steps"])
        reset(opt)
    monkeypatch.setattr(util, "reset_optimizer", recorded)
    return log


def _active_per_step(anneal):
    # deconvolve fits anneal[0] modes in its first two steps and anneal[k - 1] in step k
    return [int(anneal[0])] + [int(a) for a in anneal[:-1]]


def test_reset_exactly_when_the_active_modes_change(frames, record):
    d = _fit(frames, _cfg(reset=True), optimizer="lbfgs", n_iterations=8)
    active = _active_per_step(d.anneal)
    expected = [k for k in range(1, len(active)) if active[k] != active[k - 1]]
    assert len(expected) >= 3, active
    assert record["resets"] == expected, (active, record["resets"])
    assert record["steps"] == 8


@pytest.mark.parametrize("value", [None, False, "collapse"])
def test_no_reset_without_a_collapse(frames, record, value):
    # off, and the default 'collapse' on a fit whose step scale never collapses
    _fit(frames, _cfg(reset=value))
    assert record["resets"] == []


def test_default_is_collapse():
    assert configuration._check_config(_cfg())["optimization"]["reset_on_anneal"] == "collapse"


def test_default_is_off_bit_for_bit_without_a_collapse(frames):
    a = _fit(frames, _cfg())
    b = _fit(frames, _cfg(reset=False))
    assert torch.equal(a.modes, b.modes) and torch.equal(a.obj[0], b.obj[0])


def test_on_differs_only_by_the_resets(frames, monkeypatch):
    # with the reset made a no-op, the fit with the key on is the fit with it off, bit for bit
    off = _fit(frames, _cfg(reset=False))
    monkeypatch.setattr(util, "reset_optimizer", lambda opt: None)
    noop = _fit(frames, _cfg(reset=True))
    assert torch.equal(off.modes, noop.modes) and torch.equal(off.obj[0], noop.obj[0])
    monkeypatch.undo()
    on = _fit(frames, _cfg(reset=True))
    assert not torch.equal(off.modes, on.modes), "the reset changed nothing"


def _quadratic(x):
    a = torch.arange(1.0, x.numel() + 1.0)
    return 0.5 * torch.sum(a * (x - 1.0) ** 2) + 0.1 * torch.sum(x ** 4)


def _closure(opt, x):
    def closure():
        opt.zero_grad()
        loss = _quadratic(x)
        loss.backward()
        return loss
    return closure


@pytest.mark.parametrize("cls, kw", [(torch.optim.LBFGS, dict(lr=0.5, max_iter=5, line_search_fn="strong_wolfe")),
                                     (torch.optim.LBFGS, dict(lr=0.5, max_iter=5)),
                                     (torch.optim.Adam, dict(lr=0.05)),
                                     (torch.optim.AdamW, dict(lr=0.05))])
def test_reset_steps_as_a_new_optimizer(cls, kw):
    x = torch.linspace(-1.0, 2.0, 6).requires_grad_(True)
    opt = cls([x], **kw)
    for _ in range(4):
        opt.step(_closure(opt, x))
    assert len(opt.state) > 0
    start = x.detach().clone()
    util.reset_optimizer(opt)
    assert len(opt.state) == 0
    y = start.clone().requires_grad_(True)
    new = cls([y], **kw)
    for _ in range(3):
        opt.step(_closure(opt, x))
        new.step(_closure(new, y))
        assert torch.equal(x.detach(), y.detach())


def test_scheduler_still_steps_the_optimizer(frames, record, monkeypatch):
    made = []
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR

    def capture(opt, *a, **kw):
        s = cosine(opt, *a, **kw)
        made.append(s)
        return s
    monkeypatch.setattr(torch.optim.lr_scheduler, "CosineAnnealingLR", capture)
    d = _fit(frames, _cfg(reset=True, scheduler="cosine"), n_iterations=8)
    assert len(record["resets"]) >= 3 and len(made) == 1
    sched = made[0]
    # the scheduler drives the optimizer that took every step, to the end of its schedule
    assert all(o is sched.optimizer for o in record["optimizers"])
    assert sched.last_epoch == 8
    assert sched.optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * d.lr_modes, rel=1e-6)


@pytest.mark.parametrize("optimizer", ["adam", "adamw"])
@pytest.mark.parametrize("value", [True, "collapse"])
def test_adam_moments_never_cleared(frames, record, monkeypatch, optimizer, value):
    # Adam's and AdamW's moments are kept at the annealing whatever the option says (night 12, item A): the step count
    # before each step runs 0, 1, 2, ... and the fit is the one with the option off
    seen = []
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[optimizer]
    step = cls.step                     # torch wraps a class's step at its first instance: patch the class itself

    def peek(self, *a, **kw):
        p = self.param_groups[0]["params"][0]
        seen.append(int(self.state[p]["step"]) if p in self.state else 0)
        return step(self, *a, **kw)
    monkeypatch.setattr(cls, "step", peek)
    on = _fit(frames, _cfg(reset=value), optimizer=optimizer, n_iterations=8)
    assert seen == list(range(8)), seen
    assert record["resets"] == []
    off = _fit(frames, _cfg(reset=False), optimizer=optimizer, n_iterations=8)
    assert torch.equal(off.modes, on.modes) and torch.equal(off.obj[0], on.obj[0])


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_invalid_value_is_refused(value):
    cfg = _cfg(reset=True)
    cfg["optimization"]["reset_on_anneal"] = value
    with pytest.raises(ValueError, match="reset_on_anneal"):
        configuration._check_config(cfg)


@pytest.mark.parametrize("value", ["Collapse", "always", 0])
def test_other_strings_are_refused(value):
    cfg = _cfg(reset=True)
    cfg["optimization"]["reset_on_anneal"] = value
    with pytest.raises(ValueError, match="reset_on_anneal"):
        configuration._check_config(cfg)


def test_collapse_is_accepted():
    assert configuration._check_config(_cfg(reset="collapse"))["optimization"]["reset_on_anneal"] == "collapse"


@pytest.mark.parametrize("optimizer", ["lbfgs", "adam"])
def test_collapse_keeps_a_sound_memory_bit_for_bit(frames, record, optimizer):
    # the small problem's step scale never collapses: 'collapse' clears nothing and the fit is the one with the option off
    off = _fit(frames, _cfg(reset=False), optimizer=optimizer)
    on = _fit(frames, _cfg(reset="collapse"), optimizer=optimizer)
    assert record["resets"] == []
    assert torch.equal(off.modes, on.modes) and torch.equal(off.obj[0], on.obj[0])


def test_collapse_rule():
    x = torch.linspace(-1.0, 2.0, 6).requires_grad_(True)
    opt = torch.optim.LBFGS([x], lr=0.5, max_iter=5, line_search_fn="strong_wolfe")
    memory = {}
    assert util.lbfgs_step_scale(opt) is None
    assert not util.anneal_reset(opt, "collapse", memory) and memory["step_scale"] is None
    for _ in range(2):
        opt.step(_closure(opt, x))
    h = util.lbfgs_step_scale(opt)
    assert h is not None and h > 0
    # first change: the scale is recorded, nothing cleared
    assert not util.anneal_reset(opt, "collapse", memory) and memory["step_scale"] == h
    # a drop by x2 is kept, a drop by x1e4 (as in the stalled fits) clears the memory
    opt.state[opt._params[0]]["H_diag"] = torch.tensor(0.5 * h)
    assert not util.anneal_reset(opt, "collapse", memory) and len(opt.state) > 0
    opt.state[opt._params[0]]["H_diag"] = torch.tensor(0.5 * h * 1e-4)
    assert util.anneal_reset(opt, "collapse", memory) and len(opt.state) == 0 and memory["step_scale"] is None
    # policies False and True
    opt.step(_closure(opt, x))
    assert not util.anneal_reset(opt, False, {}) and len(opt.state) > 0
    assert util.anneal_reset(opt, True, {}) and len(opt.state) == 0


@pytest.mark.parametrize("cls", [torch.optim.Adam, torch.optim.AdamW])
@pytest.mark.parametrize("value", [False, True, "collapse"])
def test_anneal_reset_leaves_adam_alone(cls, value):
    x = torch.linspace(-1.0, 2.0, 6).requires_grad_(True)
    opt = cls([x], lr=0.05)
    opt.step(_closure(opt, x))
    memory = {}
    for _ in range(3):
        assert not util.anneal_reset(opt, value, memory)
    assert len(opt.state) > 0


@pytest.mark.parametrize("value, cleared", [(False, False), (True, True), ("collapse", True)])
def test_other_optimizers_are_restarted(value, cleared):
    # optimizers with neither a step scale nor moments (the conjugate gradients of ncg_optimizer; SGD with momentum
    # stands in for them here) are restarted unless the option is off
    x = torch.linspace(-1.0, 2.0, 6).requires_grad_(True)
    opt = torch.optim.SGD([x], lr=0.01, momentum=0.9)
    opt.step(_closure(opt, x))
    assert util.anneal_reset(opt, value, {}) is cleared
    assert (len(opt.state) == 0) is cleared


def test_cg_without_its_package_warns(frames, monkeypatch):
    import torchmfbd.deconvolution as deconvolution
    monkeypatch.setattr(deconvolution, "NGC_OPTIMIZER", False)
    with pytest.warns(RuntimeWarning, match="ncg_optimizer"):
        _fit(frames, _cfg(reset=False), optimizer="cg", n_iterations=2)
