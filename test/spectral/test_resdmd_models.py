"""Tests for resdmd applied to fitted Koopman models."""
from __future__ import annotations

import dataclasses

import numpy as np
import pykoopman as pk
import pytest
from pykoopman.regression import DMDc
from pykoopman.regression import EDMD
from pykoopman.regression import EDMDc
from pykoopman.regression import KDMD
from pykoopman.regression import MPEDMD
from pykoopman.spectral import eigenpair_residuals
from pykoopman.spectral import resdmd
from pykoopman.spectral import ResDMDResult
from sklearn.exceptions import NotFittedError

A_COEF, B_COEF, C_COEF = 0.9, 0.5, 0.3


def triangular_map_pairs(m=200, seed=0):
    """Snapshot pairs of x1 -> a x1, x2 -> b x2 + c x1^2.

    The span of {1, x1, x2, x1^2} is invariant, with Koopman eigenvalues
    1, a, b and a^2. The products x1 x2 and x2^2 leave the span of the
    monomials of degree two.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (m, 2))
    y = np.column_stack([A_COEF * x[:, 0], B_COEF * x[:, 1] + C_COEF * x[:, 0] ** 2])
    return x, y


def henon_trajectory(n=200):
    """A chaotic trajectory on which monomials of degree two are independent."""

    def step(state):
        return np.array([1 - 1.4 * state[0] ** 2 + state[1], 0.3 * state[0]])

    state = np.array([0.1, 0.1])
    for _ in range(100):
        state = step(state)
    traj = np.empty((n, 2))
    for i in range(n):
        traj[i] = state
        state = step(state)
    return traj


def two_tone_signal(n=150):
    """A scalar signal with two frequencies, as a trajectory of shape (n, 1)."""
    t = np.arange(n)
    return (np.sin(0.3 * t) + 0.5 * np.cos(0.71 * t))[:, None]


def rotation_trajectory(steps_per_period=20, n_periods=2):
    theta = 2 * np.pi / steps_per_period
    a = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    traj = np.empty((n_periods * steps_per_period + 1, 2))
    traj[0] = [1.0, 0.5]
    for i in range(len(traj) - 1):
        traj[i + 1] = a @ traj[i]
    return traj


def fitted_polynomial_edmd(x, y=None, **edmd_kwargs):
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=2), regressor=EDMD(**edmd_kwargs)
    )
    model.fit(x, y)
    return model


def test_invariant_dictionary_is_separated_from_spurious_pairs():
    x, y = triangular_map_pairs()
    model = fitted_polynomial_edmd(x, y)

    result = resdmd(model, x, y)

    assert isinstance(result, ResDMDResult)
    for exact in (1.0, A_COEF, B_COEF, A_COEF**2):
        nearest = np.argmin(np.abs(result.eigenvalues - exact))
        assert abs(result.eigenvalues[nearest] - exact) < 1e-8
        assert result.residuals[nearest] < 1e-8
    reliable = result.mask(1e-6)
    assert reliable.sum() == 4
    assert np.all(result.residuals[~reliable] > 1e-3)


def test_result_holds_the_eigenpairs_of_the_model():
    x, y = triangular_map_pairs()
    model = fitted_polynomial_edmd(x, y)

    result = resdmd(model, x, y)

    psi_x = model.observables.transform(x)
    np.testing.assert_array_equal(result.eigenvalues, model.lamda_array)
    assert result.coefficients.shape == (6, 6)
    np.testing.assert_allclose(
        psi_x @ result.coefficients, model.psi(x.T).T, atol=1e-12
    )


def test_residuals_are_those_of_the_lifted_snapshot_pairs():
    x, y = triangular_map_pairs()
    model = fitted_polynomial_edmd(x, y)
    w = np.random.default_rng(2).uniform(0.5, 1.5, len(x))

    result = resdmd(model, x, y, weights=w)

    psi_x = model.observables.transform(x)
    psi_y = model.observables.transform(y)
    want = eigenpair_residuals(psi_x, psi_y, result.eigenvalues, result.coefficients, w)
    np.testing.assert_allclose(result.residuals, want, rtol=1e-12)
    unweighted = resdmd(model, x, y).residuals
    assert np.max(np.abs(result.residuals - unweighted)) > 1e-5


def test_trajectory_and_explicit_pairs_agree():
    traj = henon_trajectory()
    model = fitted_polynomial_edmd(traj)

    from_trajectory = resdmd(model, traj)
    from_pairs = resdmd(model, traj[:-1], traj[1:])

    assert from_trajectory.residuals.max() > 1e-3
    np.testing.assert_allclose(
        from_trajectory.residuals, from_pairs.residuals, rtol=1e-12
    )


def test_residuals_may_be_computed_on_other_data_than_the_fit():
    x, y = triangular_map_pairs()
    model = fitted_polynomial_edmd(x, y)
    x_new, y_new = triangular_map_pairs(m=150, seed=7)

    result = resdmd(model, x_new, y_new)

    # exact eigenpairs stay exact on fresh data, spurious ones stay spurious
    assert result.mask(1e-6).sum() == 4
    assert np.all(result.residuals[~result.mask(1e-6)] > 1e-3)


def test_truncated_edmd_is_supported():
    x, y = triangular_map_pairs()
    model = fitted_polynomial_edmd(x, y, svd_rank=4)

    result = resdmd(model, x, y)

    psi_x = model.observables.transform(x)
    assert result.eigenvalues.shape == (4,)
    assert result.residuals.shape == (4,)
    assert result.coefficients.shape == (6, 4)
    np.testing.assert_allclose(
        psi_x @ result.coefficients, model.psi(x.T).T, atol=1e-12
    )
    assert np.all(np.isfinite(result.residuals))


def test_time_delay_observables_use_lifted_pairs():
    traj = two_tone_signal()
    model = pk.Koopman(
        observables=pk.observables.TimeDelay(delay=1, n_delays=2), regressor=EDMD()
    )
    model.fit(traj)

    result = resdmd(model, traj)

    lifted = model.observables.transform(traj)
    assert lifted.shape == (len(traj) - 2, 3)
    want = eigenpair_residuals(
        lifted[:-1], lifted[1:], result.eigenvalues, result.coefficients
    )
    np.testing.assert_allclose(result.residuals, want, rtol=1e-12)
    assert result.residuals.max() > 1e-4


def test_weights_follow_the_number_of_lifted_pairs():
    traj = two_tone_signal()
    model = pk.Koopman(
        observables=pk.observables.TimeDelay(delay=1, n_delays=2), regressor=EDMD()
    )
    model.fit(traj)
    n_pairs = len(traj) - 2 - 1

    resdmd(model, traj, weights=np.full(n_pairs, 0.5))

    with pytest.raises(ValueError, match="one weight per snapshot pair"):
        resdmd(model, traj, weights=np.ones(len(traj) - 1))


def test_mpedmd_model_is_supported():
    traj = rotation_trajectory()
    model = pk.Koopman(regressor=MPEDMD())
    model.fit(traj)

    result = resdmd(model, traj)

    np.testing.assert_allclose(np.abs(result.eigenvalues), 1.0, atol=1e-12)
    assert np.all(result.residuals < 1e-10)


def test_mpedmd_model_with_a_dictionary_that_is_not_invariant():
    traj = henon_trajectory()
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=2), regressor=MPEDMD()
    )
    model.fit(traj)

    result = resdmd(model, traj)

    lifted = model.observables.transform(traj)
    np.testing.assert_allclose(
        lifted @ result.coefficients, model.psi(traj.T).T, atol=1e-10
    )
    want = eigenpair_residuals(
        lifted[:-1], lifted[1:], result.eigenvalues, result.coefficients
    )
    np.testing.assert_allclose(result.residuals, want, rtol=1e-12)
    assert result.residuals.max() > 1e-3


def test_truncated_mpedmd_is_supported():
    traj = henon_trajectory()
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=2), regressor=MPEDMD(svd_rank=4)
    )
    model.fit(traj)

    result = resdmd(model, traj)

    lifted = model.observables.transform(traj)
    assert result.eigenvalues.shape == (4,)
    assert result.residuals.shape == (4,)
    assert result.coefficients.shape == (6, 4)
    np.testing.assert_allclose(
        lifted @ result.coefficients, model.psi(traj.T).T, atol=1e-10
    )
    want = eigenpair_residuals(
        lifted[:-1], lifted[1:], result.eigenvalues, result.coefficients
    )
    np.testing.assert_allclose(result.residuals, want, rtol=1e-12)
    assert np.all(np.isfinite(result.residuals))


def test_mpedmd_on_a_periodic_orbit_is_exact_with_svd_rank():
    # On a circle the ten monomials up to degree three are linearly dependent.
    # They span seven trigonometric polynomials, which the rotation maps into
    # themselves.
    traj = rotation_trajectory()

    def model_with(regressor):
        return pk.Koopman(
            observables=pk.observables.Polynomial(degree=3), regressor=regressor
        )

    with pytest.raises(ValueError, match="svd_rank"):
        model_with(MPEDMD()).fit(traj)
    model = model_with(MPEDMD(svd_rank=-1))
    model.fit(traj)

    result = resdmd(model, traj)

    assert result.eigenvalues.shape == (7,)
    np.testing.assert_allclose(np.abs(result.eigenvalues), 1.0, atol=1e-12)
    assert np.all(result.residuals < 1e-10)


def test_default_dmd_model_is_rejected():
    traj = rotation_trajectory()
    model = pk.Koopman()
    model.fit(traj)

    with pytest.raises(NotImplementedError, match="EDMD or MPEDMD"):
        resdmd(model, traj)


def test_kernel_dmd_model_is_rejected():
    traj = henon_trajectory(60)
    model = pk.Koopman(regressor=KDMD())
    model.fit(traj)

    with pytest.raises(NotImplementedError, match="EDMD or MPEDMD"):
        resdmd(model, traj)


def test_model_with_control_is_rejected(data_2D_linear_control_system):
    x, u, _, _ = data_2D_linear_control_system
    model = pk.Koopman(regressor=DMDc())
    model.fit(x, u=u)

    with pytest.raises(NotImplementedError, match="EDMD or MPEDMD"):
        resdmd(model, x)


def test_edmd_with_control_is_rejected(data_2D_linear_control_system):
    x, u, _, _ = data_2D_linear_control_system
    model = pk.Koopman(regressor=EDMDc())
    model.fit(x, u=u)

    with pytest.raises(NotImplementedError, match="EDMD or MPEDMD"):
        resdmd(model, x)


def test_continuous_time_model_is_rejected():
    model = pk.KoopmanContinuous(regressor=EDMD())

    with pytest.raises(NotImplementedError, match="discrete-time"):
        resdmd(model, rotation_trajectory())


def test_unfitted_model_is_rejected():
    model = pk.Koopman(regressor=EDMD())

    with pytest.raises(NotFittedError):
        resdmd(model, rotation_trajectory())


def test_object_that_is_not_a_koopman_model_is_rejected():
    with pytest.raises(TypeError, match="Koopman"):
        resdmd(EDMD(), rotation_trajectory())


def test_list_of_trajectories_is_rejected():
    traj = henon_trajectory()
    model = fitted_polynomial_edmd(traj)

    with pytest.raises(ValueError, match="2-D"):
        resdmd(model, [traj[:100], traj[100:]])
    with pytest.raises(ValueError, match="2-D"):
        resdmd(model, [traj[:120], traj[120:]])


def test_pairs_of_different_shape_are_rejected():
    x, y = triangular_map_pairs()
    model = fitted_polynomial_edmd(x, y)

    with pytest.raises(ValueError, match="x and y must have the same shape"):
        resdmd(model, x, y[:-1])
    with pytest.raises(ValueError, match="x and y must have the same shape"):
        resdmd(model, x, y[:, :1])


def test_mask_selects_pairs_up_to_the_threshold():
    result = ResDMDResult(
        eigenvalues=np.array([1.0, 0.5, 0.2]),
        residuals=np.array([1e-9, 1e-3, 0.4]),
        coefficients=np.eye(3),
    )

    np.testing.assert_array_equal(result.mask(1e-3), [True, True, False])
    np.testing.assert_array_equal(result.mask(1e-12), [False, False, False])


def three_eigenpair_result():
    """A ResDMDResult with three eigenpairs, built directly from arrays."""
    return ResDMDResult(
        eigenvalues=np.array([1.0, 0.5, 0.2]),
        residuals=np.array([1e-9, 1e-3, 0.4]),
        coefficients=np.eye(3),
    )


def test_result_is_immutable():
    result = three_eigenpair_result()

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.residuals = np.zeros(3)


def test_results_compare_by_identity():
    # a result compares by identity, as a plain object does, so == never
    # compares the array fields element by element, which would have no
    # single truth value
    result = three_eigenpair_result()
    twin = three_eigenpair_result()

    assert result == result
    assert result != twin


def test_result_is_hashable():
    # a result keeps the identity hash of object, so it can be a key of a
    # dictionary although its fields are arrays
    result = three_eigenpair_result()

    lookup = {result: "first"}

    assert lookup[result] == "first"
