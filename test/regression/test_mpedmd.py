"""Tests for the measure-preserving EDMD regressor."""
from __future__ import annotations

import numpy as np
import pykoopman as pk
import pytest
import scipy.linalg
from pykoopman.regression import MPEDMD
from sklearn.base import clone
from sklearn.exceptions import NotFittedError


def monomials(x):
    """Monomials of degree one and two of a two-dimensional state."""
    return np.column_stack(
        [x[:, 0], x[:, 1], x[:, 0] ** 2, x[:, 0] * x[:, 1], x[:, 1] ** 2]
    )


def dissipative_pairs(m=80, seed=0):
    """Lifted snapshot pairs of a contracting polynomial map, with weights."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (m, 2))
    y = np.column_stack(
        [0.9 * x[:, 0] - 0.2 * x[:, 1], 0.5 * x[:, 1] + 0.3 * x[:, 0] ** 2]
    )
    return monomials(x), monomials(y), rng.uniform(0.5, 1.5, m)


def complex_pairs(m=50, n=4, seed=3):
    """Random complex dictionary values with weights."""
    rng = np.random.default_rng(seed)
    psi_x = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    psi_y = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    return psi_x, psi_y, rng.uniform(0.5, 1.5, m)


def rotation_trajectory(n_periods=2, steps_per_period=20):
    """Trajectory of a plane rotation over full periods, and the rotation."""
    theta = 2 * np.pi / steps_per_period
    a = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    traj = np.empty((n_periods * steps_per_period + 1, 2))
    traj[0] = [1.0, 0.5]
    for i in range(len(traj) - 1):
        traj[i + 1] = a @ traj[i]
    return traj, a, theta


def row_operator(regressor):
    """The matrix K of psi_x K ~ psi_y; pykoopman stores its transpose."""
    return regressor.state_matrix_.T


def gram(psi_x, weights):
    return psi_x.conj().T @ (weights[:, None] * psi_x)


def test_eigenvalues_lie_on_unit_circle():
    psi_x, psi_y, _ = dissipative_pairs()

    regressor = MPEDMD().fit(psi_x, psi_y)

    assert regressor.eigenvalues_.shape == (5,)
    np.testing.assert_allclose(np.abs(regressor.eigenvalues_), 1.0, atol=1e-12)


def test_operator_is_unitary_in_gram_inner_product():
    psi_x, psi_y, w = dissipative_pairs()

    regressor = MPEDMD().fit(psi_x, psi_y, sample_weight=w)

    k = row_operator(regressor)
    g = gram(psi_x, w)
    np.testing.assert_allclose(k.conj().T @ g @ k, g, atol=1e-11 * np.linalg.norm(g))


def test_eigenfunction_coefficients_are_gram_orthonormal_eigenvectors():
    psi_x, psi_y, w = dissipative_pairs()

    regressor = MPEDMD().fit(psi_x, psi_y, sample_weight=w)

    coefficients = regressor._compute_psi(np.eye(5)).T
    k = row_operator(regressor)
    np.testing.assert_allclose(
        k @ coefficients, coefficients * regressor.eigenvalues_, atol=1e-10
    )
    np.testing.assert_allclose(
        coefficients.conj().T @ gram(psi_x, w) @ coefficients, np.eye(5), atol=1e-10
    )


def test_recovers_rotation_from_full_periods():
    # Over full periods the Gram matrix is a multiple of the identity, so the
    # exact EDMD matrix is already unitary in its inner product.
    traj, a, theta = rotation_trajectory()

    regressor = MPEDMD().fit(traj)

    np.testing.assert_allclose(regressor.state_matrix_, a, atol=1e-12)
    np.testing.assert_allclose(
        np.sort_complex(regressor.eigenvalues_),
        np.sort_complex(np.exp([1j * theta, -1j * theta])),
        atol=1e-12,
    )
    np.testing.assert_allclose(regressor.predict(traj[:-1]), traj[1:], atol=1e-12)


def test_fourier_dictionary_on_equispaced_circle_is_recovered():
    m, alpha = 32, 0.7
    theta = 2 * np.pi * np.arange(m) / m
    wavenumbers = np.arange(-3, 4)
    psi_x = np.exp(1j * np.outer(theta, wavenumbers))
    psi_y = np.exp(1j * np.outer(theta + alpha, wavenumbers))

    regressor = MPEDMD().fit(psi_x, psi_y)

    np.testing.assert_allclose(
        row_operator(regressor), np.diag(np.exp(1j * wavenumbers * alpha)), atol=1e-12
    )


def test_complex_dictionary_with_a_full_triangular_factor():
    # Fourier modes mixed by a complex matrix S: the triangular factor of the
    # data is complex and full, and the exact matrix S^-1 D S is unitary in
    # the inner product of the data, so mpEDMD must return it.
    m, alpha = 32, 0.7
    theta = 2 * np.pi * np.arange(m) / m
    wavenumbers = np.arange(-3, 4)
    rng = np.random.default_rng(11)
    mixing = rng.standard_normal((7, 7)) + 1j * rng.standard_normal((7, 7))
    psi_x = np.exp(1j * np.outer(theta, wavenumbers)) @ mixing
    psi_y = np.exp(1j * np.outer(theta + alpha, wavenumbers)) @ mixing
    spectrum = np.exp(1j * wavenumbers * alpha)

    regressor = MPEDMD().fit(psi_x, psi_y)

    want = np.linalg.solve(mixing, spectrum[:, None] * mixing)
    np.testing.assert_allclose(row_operator(regressor), want, atol=1e-10)
    a = regressor.state_matrix_
    v = regressor.eigenvectors_
    np.testing.assert_allclose(a @ v, v * regressor.eigenvalues_, atol=1e-10)
    np.testing.assert_allclose(regressor._compute_psi(v), np.eye(7), atol=1e-10)
    np.testing.assert_allclose(regressor.predict(psi_x), psi_y, atol=1e-10)


def test_matches_gram_square_root_form():
    # mpEDMD written with G^{1/2} instead of the QR factorization
    psi_x, psi_y, w = complex_pairs()
    g = gram(psi_x, w)
    a = psi_x.conj().T @ (w[:, None] * psi_y)
    values, vectors = scipy.linalg.eigh(g)
    g_half = (vectors * np.sqrt(values)) @ vectors.conj().T
    g_inv_half = (vectors / np.sqrt(values)) @ vectors.conj().T
    u, _, vh = scipy.linalg.svd(g_inv_half @ a.conj().T @ g_inv_half)
    want = g_inv_half @ vh.conj().T @ u.conj().T @ g_half

    regressor = MPEDMD().fit(psi_x, psi_y, sample_weight=w)

    np.testing.assert_allclose(row_operator(regressor), want, atol=1e-10)


def test_default_sample_weight_is_uniform():
    psi_x, psi_y, _ = dissipative_pairs()
    m = psi_x.shape[0]
    default = MPEDMD().fit(psi_x, psi_y).state_matrix_

    for weight in (np.full(m, 1 / m), 3.0, np.full(m, 3.0)):
        fitted = MPEDMD().fit(psi_x, psi_y, sample_weight=weight).state_matrix_
        np.testing.assert_allclose(fitted, default, atol=1e-12)


def test_sample_weight_two_equals_a_repeated_pair():
    psi_x, psi_y, _ = dissipative_pairs()
    w = np.ones(psi_x.shape[0])
    w[0] = 2.0
    repeated = MPEDMD().fit(
        np.vstack([psi_x[:1], psi_x]), np.vstack([psi_y[:1], psi_y])
    )

    weighted = MPEDMD().fit(psi_x, psi_y, sample_weight=w)

    np.testing.assert_allclose(
        weighted.state_matrix_, repeated.state_matrix_, atol=1e-11
    )


def test_sample_weight_changes_the_operator():
    psi_x, psi_y, w = dissipative_pairs()

    weighted = MPEDMD().fit(psi_x, psi_y, sample_weight=w).state_matrix_
    uniform = MPEDMD().fit(psi_x, psi_y).state_matrix_

    assert np.linalg.norm(weighted - uniform) > 1e-3


def test_trajectory_fit_equals_pair_fit():
    traj, _, _ = rotation_trajectory()
    lifted = monomials(traj)

    from_trajectory = MPEDMD().fit(lifted)
    from_pairs = MPEDMD().fit(lifted[:-1], lifted[1:])

    np.testing.assert_allclose(
        from_trajectory.state_matrix_, from_pairs.state_matrix_, atol=1e-13
    )
    assert from_trajectory.n_samples_ == len(lifted)
    assert from_trajectory.n_input_features_ == 5


def test_real_data_gives_real_operator_and_prediction():
    psi_x, psi_y, w = dissipative_pairs()

    regressor = MPEDMD().fit(psi_x, psi_y, sample_weight=w)

    assert np.isrealobj(regressor.state_matrix_)
    assert np.isrealobj(regressor.predict(psi_x))


def test_attributes_follow_the_regressor_conventions():
    psi_x, psi_y, _ = dissipative_pairs()
    x_col = psi_x[:3].T

    regressor = MPEDMD().fit(psi_x, psi_y)

    a = regressor.state_matrix_
    v = regressor.eigenvectors_
    np.testing.assert_allclose(a @ v, v * regressor.eigenvalues_, atol=1e-10)
    np.testing.assert_array_equal(regressor.ur, np.eye(5))
    np.testing.assert_array_equal(regressor.coef_, a)
    np.testing.assert_array_equal(regressor.unnormalized_modes, v)
    np.testing.assert_array_equal(regressor._compute_phi(x_col), x_col)
    np.testing.assert_allclose(
        regressor._compute_psi(x_col), np.linalg.solve(v, x_col), atol=1e-10
    )
    np.testing.assert_allclose(regressor.predict(psi_x), psi_x @ a.T, atol=1e-13)


def test_works_in_koopman_pipeline_on_a_trajectory():
    traj, a, _ = rotation_trajectory()

    model = pk.Koopman(regressor=MPEDMD())
    model.fit(traj)

    np.testing.assert_allclose(model.A, a, atol=1e-12)
    np.testing.assert_allclose(np.abs(model.lamda_array), 1.0, atol=1e-12)
    np.testing.assert_allclose(model.predict(traj[:-1]), traj[1:], atol=1e-10)
    np.testing.assert_allclose(
        model.simulate(traj[0], n_steps=10), traj[1:11], atol=1e-10
    )
    psi = model.psi(traj.T)
    np.testing.assert_allclose(
        psi[:, 1:], model.lamda_array[:, None] * psi[:, :-1], atol=1e-10
    )


def test_works_in_koopman_pipeline_on_snapshot_pairs():
    _, a, _ = rotation_trajectory()
    rng = np.random.default_rng(4)
    x = rng.uniform(-1, 1, (60, 2))
    y = x @ a.T
    observables = pk.observables.Polynomial(degree=2)

    model = pk.Koopman(observables=observables, regressor=MPEDMD())
    model.fit(x, y)

    assert model.A.shape == (6, 6)
    np.testing.assert_allclose(np.abs(model.lamda_array), 1.0, atol=1e-12)
    lifted_step = model.observables.transform(x) @ model.A.T
    np.testing.assert_allclose(
        model.predict(x), model.observables.inverse(lifted_step), atol=1e-12
    )


def test_rank_deficient_dictionary_is_rejected():
    psi_x, psi_y, _ = dissipative_pairs()
    twice_x = np.column_stack([psi_x, psi_x[:, 0]])
    twice_y = np.column_stack([psi_y, psi_y[:, 0]])

    with pytest.raises(ValueError, match="rank 5"):
        MPEDMD().fit(twice_x, twice_y)


def test_fewer_pairs_than_functions_are_rejected():
    psi_x, psi_y, _ = dissipative_pairs()

    with pytest.raises(ValueError, match="at least as many snapshot pairs"):
        MPEDMD().fit(psi_x[:4], psi_y[:4])


def test_sample_weight_per_sample_of_a_trajectory_is_rejected():
    # a trajectory of n samples has n - 1 pairs
    traj, _, _ = rotation_trajectory()

    with pytest.raises(ValueError, match="one weight per snapshot pair"):
        MPEDMD().fit(traj, sample_weight=np.ones(len(traj)))


def test_negative_sample_weight_is_rejected():
    psi_x, psi_y, w = dissipative_pairs()
    w[2] = -1.0

    with pytest.raises(ValueError, match="positive"):
        MPEDMD().fit(psi_x, psi_y, sample_weight=w)


@pytest.mark.parametrize(
    "x, y, message",
    [
        (np.ones(5), None, "2-D"),
        (np.ones((6, 2)), np.ones((5, 2)), "same shape"),
        (np.ones((1, 2)), None, "at least one snapshot pair"),
        (np.array([[1.0, np.inf], [0.0, 1.0], [1.0, 2.0]]), None, "finite"),
    ],
    ids=["one-dimensional", "y-of-other-shape", "single-sample", "infinite-entry"],
)
def test_bad_data_is_rejected(x, y, message):
    with pytest.raises(ValueError, match=message):
        MPEDMD().fit(x, y)


def test_unfitted_regressor_raises():
    regressor = MPEDMD()

    with pytest.raises(NotFittedError):
        regressor.state_matrix_
    with pytest.raises(NotFittedError):
        regressor.eigenvalues_
    with pytest.raises(NotFittedError):
        regressor.predict(np.ones((2, 2)))


def test_follows_the_scikit_learn_estimator_protocol():
    regressor = MPEDMD()

    assert regressor.get_params() == {}
    assert isinstance(clone(regressor), MPEDMD)


def test_scaling_the_dictionary_gives_the_similar_operator():
    # psi_x S K_s = psi_y S holds with K_s = S^-1 K S for a diagonal S
    psi_x, psi_y, w = dissipative_pairs()
    scale = np.array([1.0, 1e6, 1e12, 1e18, 1e-6])
    reference = row_operator(MPEDMD().fit(psi_x, psi_y, sample_weight=w))

    scaled = MPEDMD().fit(psi_x * scale, psi_y * scale, sample_weight=w)

    np.testing.assert_allclose(
        scale[:, None] * row_operator(scaled) / scale,
        reference,
        rtol=1e-8,
        atol=1e-10,
    )
    np.testing.assert_allclose(np.abs(scaled.eigenvalues_), 1.0, atol=1e-12)
