"""DeconvolutionSV with psf.coefficients_prior: a Gaussian prior on the NMF coefficients of each node and frame, with
the mean and covariance of the coefficients of the training PSFs (as fractions of unit area), in the units of the MSE so
that the weight 1 is the Bayesian one. Off by default; the basis and frames of test_sv_object_eliminated.py."""
import numpy as np
import pytest
import torch
import torchmfbd
from test_sv_object_eliminated import NMODES, NF, NPIX, basis_file, config, run  # noqa: F401  (basis_file is a fixture)


def test_prior_needs_the_training_coefficients(basis_file, tmp_path):
    f = dict(np.load(basis_file)); f.pop('coeffs')
    bare = tmp_path / "bare.npz"; np.savez(bare, **f)
    with pytest.raises(ValueError, match="coeffs"):
        torchmfbd.DeconvolutionSV(config(str(bare), prior=1.0))


def test_prior_off_is_the_fit_as_released(basis_file):
    """coefficients_prior = 0 is the default, bit for bit, in both object modes."""
    for mode in ('joint', 'eliminated'):
        a = run(config(basis_file, mode))
        b = run(config(basis_file, mode, prior=0.0))
        assert torch.equal(a.obj[0], b.obj[0])
        assert torch.equal(a.modes_lr, b.modes_lr)


def test_prior_value_and_units(basis_file):
    """Zero at the training mean; elsewhere beta * sum_seq s2 * sum dq^T S^-1 dq / (n_seq n_f n^2 / n_batches), with the
    mean and covariance recomputed here from the file."""
    d = torchmfbd.DeconvolutionSV(config(basis_file, 'eliminated', prior=2.0))
    d.n_f = NF
    f = np.load(basis_file)
    c = f['coeffs'] * f['basis'].sum(axis=1)[None, :]
    q = c / c.sum(axis=1, keepdims=True)
    cov = np.cov(q.T); cov += 1e-3 * np.linalg.eigvalsh(cov).max() * np.eye(NMODES)
    mu, prec = q.mean(axis=0), np.linalg.inv(cov)
    assert np.allclose(d.prior_mean.cpu().numpy(), mu, atol=1e-6)

    scale = d.config['optimization']['softplus_scale']
    inv_softplus = lambda y: np.log(np.expm1(scale * y)) / scale
    at_mean = torch.tensor(inv_softplus(mu), dtype=torch.float32)[None, None, :, None, None].repeat(2, NF, 1, 2, 2)
    s2 = torch.tensor([1e-3, 4e-3])
    assert abs(float(d.coefficient_prior(at_mean, s2, 1))) < 1e-9

    g = np.random.default_rng(3)
    qs = g.dirichlet(np.ones(NMODES), size=(2, NF, 2, 2))                                      # (seq, frame, gy, gx, m)
    modes = torch.tensor(inv_softplus(qs).transpose(0, 1, 4, 2, 3), dtype=torch.float32)
    dq = qs - mu
    maha = np.einsum('...i,ij,...j->...', dq, prec, dq).sum(axis=(1, 2, 3))
    expected = 2.0 * np.sum(s2.numpy() * maha) * 3 / (2 * NF * NPIX**2)
    assert float(d.coefficient_prior(modes, s2, 3)) == pytest.approx(expected, rel=1e-3)


def test_prior_pulls_the_coefficients_towards_the_training_set(basis_file):
    """With the prior the fitted fractions lie closer to the training mean, in the metric of the training covariance."""
    free = run(config(basis_file, 'eliminated'), n_iterations=15)
    held = run(config(basis_file, 'eliminated', prior=1.0), n_iterations=15)
    mu, prec = held.prior_mean, held.prior_precision
    def maha(d):
        dq = d.modes_lr.permute(0, 1, 3, 4, 2).reshape(-1, NMODES) - mu
        return float(torch.mean(torch.sum((dq @ prec) * dq, dim=1)))
    assert maha(held) < maha(free)
