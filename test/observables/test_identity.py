"""Tests for the measurement matrix of the Identity observables."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pykoopman as pk
import pytest
from numpy.testing import assert_array_equal
from pydmd import DMD
from pykoopman.observables import Identity


def traced_peak(function):
    """Return the most memory, in bytes, that numpy and Python allocate in
    `function` above what was allocated before it started."""
    started_here = not tracemalloc.is_tracing()
    if started_here:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        function()
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        if started_here:
            tracemalloc.stop()


def damped_rotation(n_features, n_samples=50):
    """A damped rotation in a random plane of `n_features` dimensions."""
    t = np.arange(n_samples)
    plane = np.stack([0.99**t * np.cos(0.3 * t), 0.99**t * np.sin(0.3 * t)], axis=1)
    return plane @ np.random.default_rng(0).standard_normal((2, n_features))


def test_default_koopman_does_not_build_an_identity_matrix():
    # The identity matrix of 2000 features would take 32 MB. Fitting, predicting,
    # simulating and reading C and W only need a few arrays of 2000 x 50.
    n_features = 2000
    x = damped_rotation(n_features)
    model = pk.Koopman()

    def fit_and_use():
        model.fit(x)
        model.predict(x[:-1])
        model.simulate(x[0], n_steps=5)
        model.C
        model.W

    assert traced_peak(fit_and_use) < n_features**2 * 8 / 4


@pytest.mark.parametrize(
    "y, dtype",
    [
        (np.array([[1.5, -2.0, 0.25, 3.0]]), np.float64),
        (np.array([[1.5, -2.0, 0.25, 3.0]], dtype=np.float32), np.float64),
        (np.array([[1, -2, 0, 3]], dtype=np.int64), np.float64),
        (np.array([[1 + 2j, -2, 0.25j, 3]]), np.complex128),
        (np.array([[1 + 2j, -2, 0.25j, 3]], dtype=np.complex64), np.complex128),
    ],
)
def test_identity_inverse_returns_its_input_as_a_new_array(y, dtype):
    # Same values and dtype as the product with the float64 identity matrix.
    observables = Identity().fit(np.zeros((3, 4)))
    result = observables.inverse(y)
    assert result.dtype == dtype
    assert_array_equal(result, y)
    assert not np.shares_memory(result, y)


def test_identity_measurement_matrix_follows_a_refit():
    observables = Identity().fit(np.zeros((3, 4)))
    assert_array_equal(observables.measurement_matrix_, np.eye(4))
    observables.fit(np.zeros((3, 6)))
    assert_array_equal(observables.measurement_matrix_, np.eye(6))


def test_koopman_C_with_identity_observables_is_a_copy_of_ur():
    x = damped_rotation(30)
    x += 0.01 * np.random.default_rng(1).standard_normal(x.shape)
    model = pk.Koopman(regressor=pk.regression.PyDMDRegressor(DMD(svd_rank=4)))
    model.fit(x)
    assert model.C.shape == (30, 4)
    assert_array_equal(model.C, model.ur)
    assert not np.shares_memory(model.C, model.ur)
