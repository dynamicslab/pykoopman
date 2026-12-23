"""Tests for the HAVOK regressor used through pykoopman.Koopman."""
from __future__ import annotations

import numpy as np
import pykoopman as pk
import pytest
from numpy.testing import assert_allclose


@pytest.fixture
def two_tone_havok_model():
    # The delay embedding of sin(t) + 0.5 cos(2.3 t + 0.4) has rank 4, so with
    # svd_rank=5 the four retained delay coordinates span every window and the
    # fifth coordinate, the forcing, is negligible. The model is fit on the
    # first 3000 samples; the tests use the samples after them.
    dt = 0.01
    t = np.arange(4000) * dt
    x = (np.sin(t) + 0.5 * np.cos(2.3 * t + 0.4))[:, np.newaxis]
    model = pk.Koopman(
        observables=pk.observables.TimeDelay(delay=1, n_delays=29),
        regressor=pk.regression.HAVOK(svd_rank=5),
    )
    model.fit(x[:3000], dt=dt)
    return model, x[3000:], dt


def test_havok_psi_and_phi_map_back_to_the_state(two_tone_havok_model):
    model, x, _ = two_tone_havok_model
    # Each window of 30 samples ends at the state x[k + 29].
    segment = x[:300]
    states = x[29:300, 0]

    assert_allclose((model.W @ model.psi(segment.T)).real.ravel(), states, atol=1e-8)
    assert_allclose((model.C @ model.phi(segment.T)).real.ravel(), states, atol=1e-8)


def test_havok_psi_evolves_with_lamda(two_tone_havok_model):
    model, x, dt = two_tone_havok_model
    segment = x[:600]
    t = dt * np.arange(segment.shape[0] - 29)

    _, errors = model.validity_check(t, segment)

    # Each error is the norm over t of psi_i(t) - exp(omega_i t) psi_i(0).
    psi = model.psi(segment.T)
    assert max(errors) < 1e-2 * np.linalg.norm(psi, axis=1).min()


def test_havok_koopman_simulate_follows_the_signal(two_tone_havok_model):
    model, x, _ = two_tone_havok_model

    x_sim = model.simulate(x[:30], n_steps=50)

    assert_allclose(x_sim[:, 0], x[30:80, 0], atol=1e-3)


def test_havok_psi_stays_accurate_when_ur_is_ill_conditioned():
    # Six tones that 60-sample windows barely resolve: the retained singular
    # values fall to the rounding level, so pinv(ur) has huge entries. psi must
    # still map back to the state through W.
    dt = 0.01
    t = np.arange(6000) * dt
    x = sum(0.3**j * np.sin((1 + 0.37 * j) * t + j) for j in range(6))
    x = x[:, np.newaxis]
    model = pk.Koopman(
        observables=pk.observables.TimeDelay(delay=1, n_delays=59),
        regressor=pk.regression.HAVOK(svd_rank=12),
    )
    model.fit(x, dt=dt)
    segment = x[:460]

    assert_allclose(
        (model.W @ model.psi(segment.T)).real.ravel(), segment[59:, 0], atol=1e-10
    )
