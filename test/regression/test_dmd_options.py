"""Tests for the options of PyDMDRegressor.

PyDMDRegressor reads svd_rank, tlsq_rank and forward_backward from the pydmd object
that it is given, takes tikhonov_regularization as its own argument, and computes the
operator itself. This file covers all of these options except forward_backward.
"""
from __future__ import annotations

import numpy as np
import pykoopman as pk
import pytest
from numpy.testing import assert_allclose
from pydmd import DMD
from pykoopman.regression import PyDMDRegressor


def noisy_waves(is_complex):
    """50 samples of a large and a small decaying wave in 10 noisy channels.

    Each wave adds 1 to the rank of the complex data and 2 to the rank of its real part.
    """
    rng = np.random.default_rng(0)

    def random(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    k = np.arange(50)[:, np.newaxis]
    waves = [1.0, 0.2] * np.array([0.99 * np.exp(0.5j), 0.97 * np.exp(1.2j)]) ** k
    x = waves @ random(2, 10) + 0.01 * random(50, 10)
    return x if is_complex else x.real


@pytest.mark.parametrize(
    "svd_rank, tlsq_rank, tikhonov, is_complex, rank",
    [
        (0, 0, None, False, 4),  # the threshold keeps both waves and drops the noise
        (0.9, 0, None, False, 2),  # the large wave has more than 90% of the energy
        (-1, 0, None, False, 10),
        (1.0, 0, None, True, 10),  # as a float this is all of the energy, not rank 1
        (2, 0, 0.01, True, 2),
        (2, 4, None, False, 2),
    ],
)
def test_dmd_with_options_equals_pydmd(svd_rank, tlsq_rank, tikhonov, is_complex, rank):
    x = noisy_waves(is_complex)
    options = {"svd_rank": svd_rank, "tlsq_rank": tlsq_rank}
    expected = DMD(**options, tikhonov_regularization=tikhonov).fit(x.T).predict(x.T)

    regressor = PyDMDRegressor(DMD(**options), tikhonov_regularization=tikhonov)
    model = pk.Koopman(regressor=regressor).fit(x)

    assert len(model.lamda_array) == rank
    assert_allclose(model.predict(x).T, expected, atol=1e-10)
    # The same step through the eigenvalues, modes and eigenfunctions
    assert_allclose(model.W @ model.lamda @ model.psi(x.T), expected, atol=1e-10)


@pytest.mark.parametrize("is_complex", [False, True])
def test_dmd_tikhonov_on_pairs_is_ridge_regression(is_complex):
    data = noisy_waves(is_complex)
    # Shuffled pairs, so the rows of x are not a trajectory
    order = np.random.default_rng(1).permutation(49)
    x, y = data[:-1][order], data[1:][order]
    regressor = PyDMDRegressor(DMD(svd_rank=-1), tikhonov_regularization=0.01)

    model = pk.Koopman(regressor=regressor).fit(x, y)

    # The minimizer b of |x b - y|^2 + c |b|^2 with c = 0.01 |x|
    c = 0.01 * np.linalg.norm(x)
    b = np.linalg.solve(x.conj().T @ x + c * np.eye(10), x.conj().T @ y)
    assert_allclose(model.predict(x), x @ b, atol=1e-10)


def test_dmd_phi_steps_with_the_state_matrix():
    x = noisy_waves(is_complex=False)
    expected = DMD(svd_rank=4).fit(x.T).predict(x.T)

    model = pk.Koopman(regressor=PyDMDRegressor(DMD(svd_rank=4))).fit(x)

    assert_allclose(model.C @ model.A @ model.phi(x.T), expected, atol=1e-10)
