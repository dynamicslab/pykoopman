"""Tests for KDMD on systems with a known answer.

For the slow manifold system x1' = mu x1, x2' = lam (x2 - x1^2), the functions 1, x1,
x1^2 and x2 - b x1^2 with b = lam / (lam - 2 mu) are Koopman eigenfunctions with the
continuous eigenvalues 0, mu, 2 mu and lam. The kernel (1 + x.y)^2 spans the six
monomials up to degree 2, so KDMD with svd_rank=6 contains these four exactly.
"""
from __future__ import annotations

import numpy as np
import pykoopman as pk
import pytest
from numpy.testing import assert_allclose
from pydmd import DMD
from pykoopman.regression import KDMD
from sklearn.gaussian_process.kernels import DotProduct

MU, LAM, DT = -0.05, -1.0, 0.5
QUADRATIC_KERNEL = DotProduct(sigma_0=1.0) ** 2


def slow_manifold(x0, n_steps):
    """Exact solution at the times 0, DT, ..., n_steps * DT."""
    t = DT * np.arange(n_steps + 1)
    b = LAM / (LAM - 2 * MU)
    x1 = x0[0] * np.exp(MU * t)
    x2 = b * x1**2 + (x0[1] - b * x0[0] ** 2) * np.exp(LAM * t)
    return np.column_stack([x1, x2])


def monomials(x):
    """The features f with f(x).f(y) = (1 + x.y)^2."""
    x1, x2 = x.T
    one, r = np.ones_like(x1), np.sqrt(2)
    return np.column_stack([one, r * x1, r * x2, x1**2, r * x1 * x2, x2**2])


@pytest.fixture
def pairs():
    # The two training trajectories of tutorial_koopman_kdmd_on_slow_manifold.ipynb
    runs = [slow_manifold(x0, n_steps=39) for x0 in ([0.3, 0.5], [-0.7, 0.3])]
    return np.vstack([x[:-1] for x in runs]), np.vstack([x[1:] for x in runs])


# The tutorial also sets tikhonov_regularization=1e-12. This moves the results below
# by less than 1e-8.
@pytest.fixture(params=[(None, 1e-9), (1e-12, 1e-6)], ids=["plain", "tikhonov"])
def model_and_atol(request, pairs):
    tikhonov, atol = request.param
    regressor = KDMD(
        svd_rank=6, kernel=QUADRATIC_KERNEL, tikhonov_regularization=tikhonov
    )
    return pk.Koopman(regressor=regressor).fit(*pairs, dt=DT), atol


def test_kdmd_model_follows_an_unseen_trajectory(model_and_atol):
    model, atol = model_and_atol
    x = slow_manifold([0.2, -0.8], n_steps=20)

    assert_allclose(model.simulate(x[0], n_steps=20), x[1:], atol=atol)
    assert_allclose(model.predict(x[:-1]), x[1:], atol=atol)
    assert_allclose(model.W @ model.psi(x.T), x.T, atol=atol)
    assert_allclose(model.C @ model.phi(x.T), x.T, atol=atol)
    assert_allclose(model.C @ model.A @ model.phi(x[:-1].T), x[1:].T, atol=atol)


def test_validity_check_ranks_the_exact_kdmd_eigenfunctions_first(model_and_atol):
    model, atol = model_and_atol
    t = DT * np.arange(21)

    index, errors = model.validity_check(t, slow_manifold([0.2, -0.8], n_steps=20))

    exact = np.sort_complex(model.continuous_lamda_array[index[:4]])
    assert_allclose(exact, [LAM, 2 * MU, MU, 0], atol=atol)
    assert_allclose(errors[:4], 0, atol=atol)
    # The flow maps x1 x2 and x2^2 out of the six monomials, so two pairs are not exact
    assert min(errors[4:]) > 0.01


def test_kdmd_tlsq_fits_the_denoised_pairs(pairs):
    x, y = pairs
    regressor = KDMD(svd_rank=6, tlsq_rank=2, kernel=QUADRATIC_KERNEL).fit(x, y)

    # Total least squares projects the columns of x and y on the two leading left
    # singular vectors of [x y], which changes the predictions by up to 0.08 here. KDMD
    # is then a regression on the monomials.
    u = np.linalg.svd(np.hstack([x, y]), full_matrices=False)[0][:, :2]
    x_denoised, y_denoised = u @ (u.T @ x), u @ (u.T @ y)
    weights = np.linalg.lstsq(monomials(x_denoised), y_denoised, rcond=None)[0]
    assert_allclose(regressor.predict(x), monomials(x) @ weights, atol=1e-10)


def test_kdmd_with_a_linear_kernel_equals_dmd():
    # The two methods agree on any data, so random numbers will do. These give one real
    # eigenvalue and a complex pair.
    x = np.random.default_rng(0).standard_normal((30, 5))
    regressor = KDMD(svd_rank=3, kernel=DotProduct(sigma_0=0.0))
    model = pk.Koopman(regressor=regressor).fit(x)
    dmd = DMD(svd_rank=3).fit(x.T)

    operator = dmd.modes @ np.diag(dmd.eigs) @ np.linalg.pinv(dmd.modes)
    assert_allclose(model.ur @ model.A @ model.ur.T, operator, atol=1e-10)
    assert_allclose(model.C @ model.A @ model.phi(x.T), operator @ x.T, atol=1e-10)
    assert np.isrealobj(model.predict(x))
    assert_allclose(model.predict(x).T, operator @ x.T, atol=1e-10)
