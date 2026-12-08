"""Tests for the measure-preserving EDMD regressor."""
from __future__ import annotations

import copy
import os
import pickle
import warnings

import numpy as np
import pykoopman as pk
import pytest
import scipy.linalg
from pykoopman.regression import EDMD
from pykoopman.regression import MPEDMD
from scipy.optimize import linear_sum_assignment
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


def fourier_pairs(m=32, alpha=0.7):
    """Fourier modes on an equispaced circle, before and after a rotation.

    The modes exp(i k theta), k = -3, ..., 3, are orthonormal for the weights
    1/m, and the rotation by alpha multiplies mode k by exp(i k alpha).
    Returns the modes at the nodes, at the rotated nodes, and these factors.
    """
    theta = 2 * np.pi * np.arange(m) / m
    wavenumbers = np.arange(-3, 4)
    return (
        np.exp(1j * np.outer(theta, wavenumbers)),
        np.exp(1j * np.outer(theta + alpha, wavenumbers)),
        np.exp(1j * wavenumbers * alpha),
    )


AMPLITUDES = np.array([0.25, 2.0, 8.0, 0.5, 4.0, 1.0, 0.125])


def fourier_pairs_with_known_singular_values(amplitudes=AMPLITUDES, seed=12):
    """Ten dependent functions whose data have the given singular values.

    With the orthonormal Fourier modes F and a matrix Q with orthonormal
    columns, psi = F diag(amplitudes) Q^H is a singular value decomposition of
    the data. Returns psi_x, psi_y, Q and the factors by which the rotation
    multiplies the modes.
    """
    f_x, f_y, spectrum = fourier_pairs()
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.standard_normal((10, 7)) + 1j * rng.standard_normal((10, 7)))
    q = q[0]
    return (f_x * amplitudes) @ q.conj().T, (f_y * amplitudes) @ q.conj().T, q, spectrum


def scaled_complex_pairs(m=50, seed=3):
    """Random complex dictionary values with columns of different size.

    The singular values of the data are well separated, so that the directions
    which a truncation retains do not depend on rounding.
    """
    rng = np.random.default_rng(seed)
    scale = np.array([4.0, 2.5, 1.5, 1.0, 0.6, 0.3])
    psi_x = (rng.standard_normal((m, 6)) + 1j * rng.standard_normal((m, 6))) * scale
    psi_y = (rng.standard_normal((m, 6)) + 1j * rng.standard_normal((m, 6))) * scale
    return psi_x, psi_y, rng.uniform(0.5, 1.5, m)


def lifted_circle(scale=1.0):
    """Monomials up to degree three along full periods of a plane rotation.

    On a circle the ten monomials span the trigonometric polynomials of degree
    three, a space of dimension seven, on which the rotation by theta has the
    eigenvalues exp(i k theta), k = -3, ..., 3. Returns the lifted trajectory,
    the observables, the rotation matrix and these eigenvalues. ``scale``
    multiplies the state, so that the monomials differ in size.
    """
    traj, a, theta = rotation_trajectory()
    traj = scale * traj
    observables = pk.observables.Polynomial(degree=3).fit(traj)
    spectrum = np.exp(1j * theta * np.arange(-3, 4))
    return observables.transform(traj), observables, a, spectrum


def lifted_operator(regressor):
    """The matrix L of predict(x) = x @ L on the full dictionary.

    Unlike state_matrix_ and ur, it does not depend on the basis that the
    singular value decomposition returns for the retained directions.
    """
    ur = regressor.ur
    return ur.conj() @ regressor.state_matrix_.T @ ur.T


def spectrum_distance(got, want):
    """Largest distance between two sets of eigenvalues after pairing them."""
    assert np.shape(got) == np.shape(want)
    cost = np.abs(np.asarray(want)[:, None] - np.asarray(got)[None, :])
    rows, cols = linear_sum_assignment(cost)
    return cost[rows, cols].max()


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
    # Compared as sets: the real parts of the conjugate pair agree up to
    # rounding, so the order after sorting would depend on the platform.
    spectrum = np.exp([1j * theta, -1j * theta])
    assert spectrum_distance(regressor.eigenvalues_, spectrum) < 1e-12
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
        (np.ones(5), None, "x must be a 2-D array"),
        (np.ones((4, 3, 2)), None, "x must be a 2-D array"),
        (np.ones((6, 2)), np.ones(6), "psi_x and psi_y must be 2-D arrays"),
        (np.ones((6, 2)), np.ones((5, 2)), "same shape"),
        (np.ones((1, 2)), None, "at least one snapshot pair"),
        (np.array([[1.0, np.inf], [0.0, 1.0], [1.0, 2.0]]), None, "finite"),
        (
            np.array([["a", "b"], ["c", "d"], ["e", "f"]]),
            None,
            "real or complex numbers",
        ),
        (
            np.array([[1.0, None], [0.0, 1.0], [1.0, 2.0]], dtype=object),
            None,
            "real or complex numbers",
        ),
    ],
    ids=[
        "one-dimensional",
        "three-dimensional",
        "one-dimensional-y",
        "y-of-other-shape",
        "single-sample",
        "infinite-entry",
        "strings",
        "missing-entry",
    ],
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

    assert regressor.get_params() == {"svd_rank": None}
    assert isinstance(clone(regressor), MPEDMD)
    assert clone(MPEDMD(svd_rank=3)).svd_rank == 3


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


def test_svd_rank_resolves_a_rank_deficient_dictionary():
    # Seven Fourier modes are mixed into ten functions by a complex matrix.
    # pinv(mix) D mix maps psi_x to psi_y exactly and is unitary on the seven
    # directions that the data resolve, so mpEDMD must return it.
    f_x, f_y, spectrum = fourier_pairs()
    rng = np.random.default_rng(11)
    mix = rng.standard_normal((7, 10)) + 1j * rng.standard_normal((7, 10))
    psi_x, psi_y = f_x @ mix, f_y @ mix

    regressor = MPEDMD(svd_rank=-1).fit(psi_x, psi_y)

    assert regressor.state_matrix_.shape == (7, 7)
    assert regressor.ur.shape == (10, 7)
    assert regressor.n_input_features_ == 10
    assert regressor.n_samples_ == 32
    want = np.linalg.pinv(mix) @ (spectrum[:, None] * mix)
    np.testing.assert_allclose(lifted_operator(regressor), want, atol=1e-10)
    assert spectrum_distance(regressor.eigenvalues_, spectrum) < 1e-10
    np.testing.assert_allclose(regressor.predict(psi_x), psi_y, atol=1e-10)


def test_svd_rank_keeps_the_directions_with_the_largest_singular_values():
    # The four largest amplitudes belong to the modes 2, 4, 1 and 5, and the
    # rotation multiplies each retained mode by its own factor.
    psi_x, psi_y, q, spectrum = fourier_pairs_with_known_singular_values()
    kept = [2, 4, 1, 5]

    regressor = MPEDMD(svd_rank=4).fit(psi_x, psi_y)

    assert regressor.state_matrix_.shape == (4, 4)
    assert regressor.ur.shape == (10, 4)
    want = (q[:, kept] * spectrum[kept]) @ q[:, kept].conj().T
    np.testing.assert_allclose(lifted_operator(regressor), want, atol=1e-10)
    assert spectrum_distance(regressor.eigenvalues_, spectrum[kept]) < 1e-10


@pytest.mark.parametrize("share, rank", [(0.7, 1), (0.9, 2), (0.95, 3), (0.999, 5)])
def test_svd_rank_between_zero_and_one_is_a_share_of_the_energy(share, rank):
    # The squared singular values 64, 16, 4, 1, 0.25, ... have the cumulative
    # shares 0.750, 0.938, 0.984, 0.996, 0.9991, ...
    psi_x, psi_y, _, _ = fourier_pairs_with_known_singular_values()

    regressor = MPEDMD(svd_rank=share).fit(psi_x, psi_y)

    assert regressor.state_matrix_.shape == (rank, rank)


def test_truncated_fit_is_mpedmd_in_the_projected_dictionary():
    # The reduced dictionary is psi @ p, with the leading right singular
    # vectors p of the weighted data.
    psi_x, psi_y, w = scaled_complex_pairs()
    sqrt_w = np.sqrt(w)[:, None]
    p = np.linalg.svd(sqrt_w * psi_x, full_matrices=False)[2].conj().T[:, :3]
    reference = MPEDMD().fit(psi_x @ p, psi_y @ p, sample_weight=w)

    regressor = MPEDMD(svd_rank=3).fit(psi_x, psi_y, sample_weight=w)

    want = p @ row_operator(reference) @ p.conj().T
    np.testing.assert_allclose(lifted_operator(regressor), want, atol=1e-10)
    assert spectrum_distance(regressor.eigenvalues_, reference.eigenvalues_) < 1e-10
    # each eigenfunction agrees with one of the reference up to a factor of
    # modulus one
    coefficients = regressor._compute_psi(np.eye(6)).T
    want_coefficients = p @ reference._compute_psi(np.eye(3)).T
    overlap = np.abs(coefficients.conj().T @ gram(psi_x, w) @ want_coefficients)
    np.testing.assert_allclose(overlap.max(axis=0), 1.0, atol=1e-9)


def test_truncated_operator_is_unitary_in_the_reduced_gram_inner_product():
    psi_x, psi_y, w = dissipative_pairs()

    regressor = MPEDMD(svd_rank=3).fit(psi_x, psi_y, sample_weight=w)

    assert regressor.eigenvalues_.shape == (3,)
    np.testing.assert_allclose(np.abs(regressor.eigenvalues_), 1.0, atol=1e-12)
    basis = regressor.ur.conj()
    k = row_operator(regressor)
    g = basis.conj().T @ gram(psi_x, w) @ basis
    np.testing.assert_allclose(k.conj().T @ g @ k, g, atol=1e-11 * np.linalg.norm(g))


def test_truncated_eigenfunctions_are_gram_orthonormal_eigenvectors():
    psi_x, psi_y, w = dissipative_pairs()

    regressor = MPEDMD(svd_rank=3).fit(psi_x, psi_y, sample_weight=w)

    coefficients = regressor._compute_psi(np.eye(5)).T
    assert coefficients.shape == (5, 3)
    np.testing.assert_allclose(
        lifted_operator(regressor) @ coefficients,
        coefficients * regressor.eigenvalues_,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        coefficients.conj().T @ gram(psi_x, w) @ coefficients, np.eye(3), atol=1e-10
    )


def test_truncated_attributes_follow_the_regressor_conventions():
    psi_x, psi_y, w = scaled_complex_pairs()
    x_col = psi_x[:3].T

    regressor = MPEDMD(svd_rank=4).fit(psi_x, psi_y, sample_weight=w)

    a = regressor.state_matrix_
    v = regressor.eigenvectors_
    ur = regressor.ur
    assert a.shape == (4, 4)
    assert ur.shape == (6, 4)
    np.testing.assert_allclose(ur.conj().T @ ur, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(a @ v, v * regressor.eigenvalues_, atol=1e-10)
    np.testing.assert_array_equal(regressor.coef_, a)
    np.testing.assert_allclose(regressor.unnormalized_modes, ur @ v, atol=1e-12)
    np.testing.assert_allclose(
        regressor._compute_phi(x_col), ur.conj().T @ x_col, atol=1e-12
    )
    np.testing.assert_allclose(
        regressor._compute_psi(x_col),
        np.linalg.solve(v, ur.conj().T @ x_col),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        regressor.predict(psi_x), psi_x @ ur.conj() @ a.T @ ur.T, atol=1e-12
    )


@pytest.mark.parametrize("svd_rank", [3, 0, 0.9, -1, 1.0])
def test_svd_rank_keeps_the_same_directions_as_edmd(svd_rank):
    # For equal weights the weighted data are a multiple of the data, so both
    # regressors truncate the same singular value decomposition.
    psi_x, psi_y, _ = scaled_complex_pairs()
    edmd = EDMD(svd_rank=svd_rank).fit(psi_x, psi_y)

    regressor = MPEDMD(svd_rank=svd_rank).fit(psi_x, psi_y)

    assert regressor.ur.shape == edmd.ur.shape
    np.testing.assert_allclose(
        regressor.ur @ regressor.ur.conj().T, edmd.ur @ edmd.ur.conj().T, atol=1e-10
    )


def test_numpy_integer_svd_rank_is_a_number_of_directions():
    psi_x, psi_y, _ = scaled_complex_pairs()

    regressor = MPEDMD(svd_rank=np.int64(3)).fit(psi_x, psi_y)

    assert regressor.state_matrix_.shape == (3, 3)


def test_integer_above_the_numerical_rank_is_reduced_with_a_warning():
    lifted, _, _, spectrum = lifted_circle()

    with pytest.warns(UserWarning, match="numerical rank 7"):
        regressor = MPEDMD(svd_rank=10).fit(lifted)

    assert regressor.state_matrix_.shape == (7, 7)
    assert spectrum_distance(regressor.eigenvalues_, spectrum) < 1e-10
    np.testing.assert_allclose(regressor.predict(lifted[:-1]), lifted[1:], atol=1e-10)


@pytest.mark.parametrize("svd_rank", [-1, 1.0, 7])
def test_polynomials_on_a_circle_reproduce_the_rotation(svd_rank):
    lifted, observables, a, spectrum = lifted_circle()
    radius = np.hypot(1.0, 0.5)
    angles = np.random.default_rng(0).uniform(0, 2 * np.pi, 5)
    new = radius * np.column_stack([np.cos(angles), np.sin(angles)])

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        regressor = MPEDMD(svd_rank=svd_rank).fit(lifted)

    assert regressor.state_matrix_.shape == (7, 7)
    assert spectrum_distance(regressor.eigenvalues_, spectrum) < 1e-10
    # The retained functions span all polynomials on the circle, so the model
    # is exact at points of the circle that are not in the data.
    np.testing.assert_allclose(
        regressor.predict(observables.transform(new)),
        observables.transform(new @ a.T),
        atol=1e-10,
    )


def test_small_singular_value_above_rounding_is_kept():
    # One mode is a million times weaker than the others. The data still
    # resolve it, so "all directions" must include it.
    amplitudes = np.array([1.0, 2.0, 1e-6, 0.5, 4.0, 1.5, 3.0])
    psi_x, psi_y, _, spectrum = fourier_pairs_with_known_singular_values(amplitudes)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        regressor = MPEDMD(svd_rank=-1).fit(psi_x, psi_y)

    assert regressor.state_matrix_.shape == (7, 7)
    assert spectrum_distance(regressor.eigenvalues_, spectrum) < 1e-8


def test_weakly_resolved_direction_is_kept_with_a_warning_about_accuracy():
    # A mode at 1e-11 of the largest is above the rounding level of the data,
    # so it is kept, but only a few of its digits are resolved.
    amplitudes = np.array([1.0, 2.0, 4e-11, 0.5, 4.0, 1.5, 3.0])
    psi_x, psi_y, _, spectrum = fourier_pairs_with_known_singular_values(amplitudes)

    with pytest.warns(UserWarning, match="span a factor"):
        regressor = MPEDMD(svd_rank=-1).fit(psi_x, psi_y)

    assert regressor.state_matrix_.shape == (7, 7)
    assert spectrum_distance(regressor.eigenvalues_, spectrum) < 1e-3


@pytest.mark.parametrize("scale", [1e2, 1e4])
def test_large_state_with_a_well_conditioned_projection_gives_no_warning(scale):
    # The monomials then differ in size by up to 1e12, but the singular values
    # of the seven retained directions span only about the scale.
    lifted, _, _, spectrum = lifted_circle(scale=scale)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        regressor = MPEDMD(svd_rank=-1).fit(lifted)

    assert regressor.state_matrix_.shape == (7, 7)
    assert spectrum_distance(regressor.eigenvalues_, spectrum) < 1e-8


@pytest.mark.parametrize("svd_rank", [-1, 4, 0.999])
def test_small_components_of_a_field_give_no_warning(svd_rank):
    # Two travelling waves under a narrow envelope, on more grid points than
    # snapshots. Far from the centre the components are smaller than the
    # largest by twelve orders of magnitude. That is ordinary for a field and
    # does no harm: the prediction is accurate relative to the field.
    points = np.linspace(-1, 1, 200)
    times = np.arange(41) * 2 * np.pi / 20
    envelope = np.maximum(np.exp(-0.5 * (points / 0.08) ** 2), 1e-12)
    waves = sum(
        amplitude * np.cos(k * np.pi * points[None, :] - k * times[:, None])
        for k, amplitude in ((3, 1.0), (7, 0.3))
    )
    field = waves * envelope

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        regressor = MPEDMD(svd_rank=svd_rank).fit(field)

    assert regressor.ur.shape == (200, 4)
    np.testing.assert_allclose(regressor.predict(field[:-1]), field[1:], atol=1e-10)


def test_function_lost_to_its_small_size_is_reported():
    # The third function is independent of the others but 1e-18 times their
    # size, which is below the rounding level of the weighted data.
    psi_x, psi_y, _ = dissipative_pairs()
    scale = np.array([1.0, 1.0, 1e-18, 1.0, 1.0])

    with pytest.warns(UserWarning, match="linearly independent") as caught:
        regressor = MPEDMD(svd_rank=-1).fit(psi_x * scale, psi_y * scale)

    assert regressor.state_matrix_.shape == (4, 4)
    # the four directions that remain are well conditioned
    assert not any("span a factor" in str(warning.message) for warning in caught)


def test_optimal_threshold_keeps_no_direction_at_rounding_level():
    # One Fourier mode in ten functions. Nine singular values are rounding
    # noise, and the threshold of pydmd is a multiple of their median.
    f_x, f_y, spectrum = fourier_pairs()
    rng = np.random.default_rng(13)
    mix = rng.standard_normal((1, 10)) + 1j * rng.standard_normal((1, 10))
    psi_x, psi_y = f_x[:, 4:5] @ mix, f_y[:, 4:5] @ mix

    regressor = MPEDMD(svd_rank=0).fit(psi_x, psi_y)

    assert regressor.state_matrix_.shape == (1, 1)
    np.testing.assert_allclose(regressor.eigenvalues_, spectrum[4:5], atol=1e-10)


@pytest.mark.parametrize(
    "svd_rank, same_as",
    [(-1.0, -1), (np.float64(1.0), -1), (0.0, 0)],
    ids=["minus-one-as-a-float", "numpy-one-point-zero", "zero-as-a-float"],
)
def test_equal_number_of_another_type_means_the_same(svd_rank, same_as):
    psi_x, psi_y, _ = scaled_complex_pairs()
    reference = MPEDMD(svd_rank=same_as).fit(psi_x, psi_y)

    regressor = MPEDMD(svd_rank=svd_rank).fit(psi_x, psi_y)

    assert regressor.state_matrix_.shape == reference.state_matrix_.shape
    np.testing.assert_allclose(
        lifted_operator(regressor), lifted_operator(reference), atol=1e-12
    )


def test_rank_error_of_the_default_points_to_svd_rank():
    # the hint also says that the projection, unlike the default, depends on
    # the size of the dictionary functions
    lifted, _, _, _ = lifted_circle()

    with pytest.raises(ValueError, match="rank 7.*svd_rank.*depends on the size"):
        MPEDMD().fit(lifted)


def test_too_few_pairs_error_of_the_default_points_to_svd_rank():
    psi_x, psi_y, _ = dissipative_pairs()

    with pytest.raises(ValueError, match="at least as many.*svd_rank"):
        MPEDMD().fit(psi_x[:4], psi_y[:4])


def test_sample_weight_two_equals_a_repeated_pair_with_truncation():
    # the weights also enter the singular value decomposition
    psi_x, psi_y, _ = scaled_complex_pairs()
    w = np.ones(psi_x.shape[0])
    w[0] = 2.0
    repeated = MPEDMD(svd_rank=3).fit(
        np.vstack([psi_x[:1], psi_x]), np.vstack([psi_y[:1], psi_y])
    )

    weighted = MPEDMD(svd_rank=3).fit(psi_x, psi_y, sample_weight=w)

    np.testing.assert_allclose(
        lifted_operator(weighted), lifted_operator(repeated), atol=1e-10
    )


def test_fewer_pairs_than_functions_are_accepted_with_svd_rank():
    # one period of a plane rotation, embedded in forty dimensions
    traj, _, theta = rotation_trajectory(n_periods=1)
    embedding = np.linalg.qr(np.random.default_rng(5).standard_normal((40, 2)))[0]
    lifted = traj @ embedding.T

    regressor = MPEDMD(svd_rank=-1).fit(lifted)

    assert regressor.ur.shape == (40, 2)
    want = np.exp([1j * theta, -1j * theta])
    assert spectrum_distance(regressor.eigenvalues_, want) < 1e-10
    np.testing.assert_allclose(regressor.predict(lifted[:-1]), lifted[1:], atol=1e-10)


def test_real_data_gives_real_truncated_operator_and_prediction():
    psi_x, psi_y, w = dissipative_pairs()

    regressor = MPEDMD(svd_rank=3).fit(psi_x, psi_y, sample_weight=w)

    assert np.isrealobj(regressor.state_matrix_)
    assert np.isrealobj(regressor.ur)
    assert np.isrealobj(regressor.predict(psi_x))


@pytest.mark.parametrize(
    "svd_rank",
    [-2, 2.5, 1.5, 5.0, -0.5, float("nan"), float("inf"), "full", True, 1j, [3]],
    ids=[
        "minus-two",
        "two-and-a-half",
        "one-and-a-half",
        "five-as-a-float",
        "negative-share",
        "nan",
        "infinity",
        "string",
        "bool",
        "complex",
        "list",
    ],
)
def test_bad_svd_rank_is_rejected_by_fit(svd_rank):
    psi_x, psi_y, _ = dissipative_pairs()
    regressor = MPEDMD(svd_rank=svd_rank)

    with pytest.raises(ValueError, match="svd_rank"):
        regressor.fit(psi_x, psi_y)


def test_dictionary_that_vanishes_on_the_data_is_rejected_with_svd_rank():
    with pytest.raises(ValueError, match="vanishes"):
        MPEDMD(svd_rank=-1).fit(np.zeros((6, 3)), np.ones((6, 3)))


def test_rank_warning_is_shown_by_a_koopman_model():
    traj, _, _ = rotation_trajectory()
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=3), regressor=MPEDMD(svd_rank=10)
    )

    with pytest.warns(UserWarning, match="numerical rank 7"):
        model.fit(traj)

    assert model.A.shape == (7, 7)


@pytest.mark.parametrize("svd_rank", [None, -1])
def test_failed_fit_leaves_the_fitted_state_untouched(svd_rank):
    psi_x, psi_y, _ = dissipative_pairs()
    regressor = MPEDMD(svd_rank=svd_rank).fit(psi_x, psi_y)
    state_matrix = regressor.state_matrix_.copy()

    with pytest.raises(ValueError):
        regressor.fit(np.zeros((6, 3)), np.ones((6, 3)))

    assert regressor.n_input_features_ == 5
    assert regressor.n_samples_ == 80
    np.testing.assert_array_equal(regressor.state_matrix_, state_matrix)
    assert regressor.predict(psi_x).shape == psi_x.shape


@pytest.mark.parametrize("scale", [1e-20, 1e10])
def test_truncation_does_not_depend_on_the_overall_size_of_the_data(scale):
    # the threshold for a vanishing singular value is relative to the largest
    lifted, _, _, spectrum = lifted_circle()

    regressor = MPEDMD(svd_rank=-1).fit(scale * lifted)

    assert regressor.state_matrix_.shape == (7, 7)
    assert spectrum_distance(regressor.eigenvalues_, spectrum) < 1e-10


@pytest.mark.parametrize("first, second", [(3, None), (None, 3)])
def test_refit_with_another_svd_rank_replaces_the_fitted_state(first, second):
    psi_x, psi_y, _ = dissipative_pairs()
    x_col = psi_x[:3].T
    reference = MPEDMD(svd_rank=second).fit(psi_x, psi_y)
    regressor = MPEDMD(svd_rank=first).fit(psi_x, psi_y)

    regressor.set_params(svd_rank=second).fit(psi_x, psi_y)

    for name in ("ur", "state_matrix_", "eigenvalues_", "unnormalized_modes"):
        np.testing.assert_allclose(
            getattr(regressor, name), getattr(reference, name), rtol=0, atol=1e-12
        )
    np.testing.assert_allclose(
        regressor._compute_psi(x_col), reference._compute_psi(x_col), atol=1e-12
    )
    np.testing.assert_allclose(
        regressor.predict(psi_x), reference.predict(psi_x), atol=1e-12
    )


def test_truncation_works_in_koopman_pipeline_on_a_trajectory():
    traj, _, theta = rotation_trajectory()
    spectrum = np.exp(1j * theta * np.arange(-3, 4))

    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=3), regressor=MPEDMD(svd_rank=-1)
    )
    model.fit(traj)

    assert model.A.shape == (7, 7)
    assert model.ur.shape == (10, 7)
    assert model.C.shape == (2, 7)
    assert model.W.shape == (2, 7)
    assert spectrum_distance(model.lamda_array, spectrum) < 1e-10
    np.testing.assert_allclose(model.predict(traj[:-1]), traj[1:], atol=1e-10)
    np.testing.assert_allclose(
        model.simulate(traj[0], n_steps=10), traj[1:11], atol=1e-10
    )
    psi = model.psi(traj.T)
    np.testing.assert_allclose(
        psi[:, 1:], model.lamda_array[:, None] * psi[:, :-1], atol=1e-10
    )
    phi = model.phi(traj.T)
    assert phi.shape == (7, len(traj))
    np.testing.assert_allclose(phi[:, 1:], model.A @ phi[:, :-1], atol=1e-10)


def test_truncation_works_in_koopman_pipeline_on_snapshot_pairs():
    _, a, _ = rotation_trajectory()
    rng = np.random.default_rng(4)
    x = rng.uniform(-1, 1, (60, 2))
    y = x @ a.T
    observables = pk.observables.Polynomial(degree=2)

    model = pk.Koopman(observables=observables, regressor=MPEDMD(svd_rank=4))
    model.fit(x, y)

    assert model.A.shape == (4, 4)
    assert model.ur.shape == (6, 4)
    np.testing.assert_allclose(np.abs(model.lamda_array), 1.0, atol=1e-12)
    lifted_step = (
        model.observables.transform(x) @ model.ur.conj() @ model.A.T @ model.ur.T
    )
    np.testing.assert_allclose(
        model.predict(x), model.observables.inverse(lifted_step), atol=1e-12
    )


@pytest.mark.parametrize("svd_rank", [1, np.int64(1)], ids=["int", "numpy-int64"])
def test_svd_rank_one_keeps_the_leading_direction(svd_rank):
    # The integer 1 is a number of directions, unlike the float 1.0, which
    # keeps all. The largest amplitude, 8, belongs to mode 2, so the retained
    # function is psi @ q[:, 2], eight times mode 2, which the rotation
    # multiplies by spectrum[2].
    psi_x, psi_y, q, spectrum = fourier_pairs_with_known_singular_values()

    regressor = MPEDMD(svd_rank=svd_rank).fit(psi_x, psi_y)

    assert regressor.ur.shape == (10, 1)
    want = spectrum[2] * np.outer(q[:, 2], q[:, 2].conj())
    np.testing.assert_allclose(lifted_operator(regressor), want, atol=1e-10)
    np.testing.assert_allclose(regressor.eigenvalues_, spectrum[2:3], atol=1e-10)


@pytest.mark.parametrize(
    "svd_rank, kept",
    [(3, 3), (0.9, 3), (0, 2)],
    ids=["three-directions", "share-of-the-energy", "hard-threshold"],
)
def test_directions_removed_on_purpose_are_not_reported_as_lost(svd_rank, kept):
    # The six functions are independent on the data, so fit would warn about
    # lost functions if it counted the directions that svd_rank leaves out
    # among those that the rank threshold removes. The singular values of the
    # weighted data are 5.7, 3.6, 2.1, 1.3, 0.81 and 0.38. The shares of the
    # energy after two and three directions are 0.87 and 0.95, and the optimal
    # hard threshold, 2.8, lies between the second and the third. The kept
    # directions are well conditioned, so no warning is expected at all.
    psi_x, psi_y, _ = scaled_complex_pairs()

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        regressor = MPEDMD(svd_rank=svd_rank).fit(psi_x, psi_y)

    assert regressor.ur.shape == (6, kept)


def test_rounding_errors_above_a_millionth_of_a_direction_are_reported():
    # The weakest mode is chosen so that rounding errors, about eps times the
    # largest singular value 8, are 6e-6 of it. That is six times the share
    # of 1e-6 at which fit warns, and fit would stay silent if that share were
    # ten times larger. The mode lies far above the rank threshold of about
    # 6e-14 and is kept. svd_rank=7 keeps the seven modes, so that the three
    # directions at rounding level do not meet the rank threshold.
    amplitudes = AMPLITUDES.copy()
    amplitudes[6] = 8 * np.finfo(float).eps / 6e-6
    psi_x, psi_y, _, _ = fourier_pairs_with_known_singular_values(amplitudes)

    with pytest.warns(UserWarning, match="span a factor"):
        regressor = MPEDMD(svd_rank=7).fit(psi_x, psi_y)

    assert regressor.ur.shape == (10, 7)


def test_rounding_errors_below_a_millionth_of_a_direction_are_not_reported():
    # The weakest mode is chosen so that rounding errors, about eps times the
    # largest singular value 8, are 1.5e-7 of it, more than six times below
    # the share of 1e-6 at which fit warns.
    amplitudes = AMPLITUDES.copy()
    amplitudes[6] = 8 * np.finfo(float).eps / 1.5e-7
    psi_x, psi_y, _, _ = fourier_pairs_with_known_singular_values(amplitudes)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        regressor = MPEDMD(svd_rank=7).fit(psi_x, psi_y)

    assert regressor.ur.shape == (10, 7)


def test_numerical_rank_warning_points_at_the_code_that_calls_fit():
    # The five functions have rank 5 on the data, below svd_rank=6. The
    # warning should be attributed to this file, which calls fit, and not to
    # the module of MPEDMD or to pytest. Only the file names are compared,
    # because pytest may run a cached copy of this module whose code still
    # carries the path of an earlier checkout.
    psi_x, psi_y, _ = dissipative_pairs()

    with pytest.warns(UserWarning, match="numerical rank 5") as caught:
        MPEDMD(svd_rank=6).fit(psi_x, psi_y)

    [warning] = [item for item in caught if "numerical rank" in str(item.message)]
    assert os.path.basename(warning.filename) == os.path.basename(__file__)


def test_size_warning_points_at_the_code_that_calls_fit():
    # The third function is independent of the others but 1e-18 times their
    # size, so that it is lost and fit warns. The warning should be attributed
    # to this file, which calls fit, and not to the module of MPEDMD or to
    # pytest. Only the file names are compared, because a cached copy of this
    # module may still carry the path of an earlier checkout.
    psi_x, psi_y, _ = dissipative_pairs()
    scale = np.array([1.0, 1.0, 1e-18, 1.0, 1.0])

    with pytest.warns(UserWarning, match="linearly independent") as caught:
        MPEDMD(svd_rank=-1).fit(psi_x * scale, psi_y * scale)

    [warning] = [item for item in caught if "linearly independent" in str(item.message)]
    assert os.path.basename(warning.filename) == os.path.basename(__file__)


@pytest.mark.parametrize("svd_rank, rank", [(None, 5), (3, 3)])
def test_compute_phi_takes_a_vector_as_one_column(svd_rank, rank):
    # As in the other regressors, a 1-D array is a single column.
    psi_x, psi_y, _ = dissipative_pairs()
    regressor = MPEDMD(svd_rank=svd_rank).fit(psi_x, psi_y)
    vector = psi_x[7]

    phi = regressor._compute_phi(vector)

    assert phi.shape == (rank, 1)
    np.testing.assert_allclose(
        phi, regressor._compute_phi(vector[:, None]), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("svd_rank, rank", [(None, 5), (3, 3)])
def test_compute_psi_takes_a_vector_as_one_column(svd_rank, rank):
    # As in the other regressors, a 1-D array is a single column.
    psi_x, psi_y, _ = dissipative_pairs()
    regressor = MPEDMD(svd_rank=svd_rank).fit(psi_x, psi_y)
    vector = psi_x[7]

    psi = regressor._compute_psi(vector)

    assert psi.shape == (rank, 1)
    np.testing.assert_allclose(
        psi, regressor._compute_psi(vector[:, None]), rtol=0, atol=1e-12
    )


def test_dictionary_of_one_function_is_accepted():
    # The Fourier mode exp(2 i theta) is an eigenfunction of the rotation, so
    # the 1 x 1 matrix is its eigenvalue exp(2 i alpha).
    f_x, f_y, spectrum = fourier_pairs()

    regressor = MPEDMD().fit(f_x[:, 5:6], f_y[:, 5:6])

    np.testing.assert_allclose(
        regressor.state_matrix_, [[spectrum[5]]], rtol=0, atol=1e-12
    )


def test_one_pair_of_one_function_gives_the_closest_number_of_modulus_one():
    # mpEDMD minimizes |2 k + 3| over all k of modulus one, which gives k = -1.
    regressor = MPEDMD().fit([[2.0]], [[-3.0]])

    np.testing.assert_allclose(regressor.state_matrix_, [[-1.0]], rtol=0, atol=1e-14)


def test_as_many_pairs_as_functions_are_accepted():
    # Seven Fourier modes are orthonormal on seven equispaced points, so the
    # square data still determine the diagonal matrix of the rotation.
    psi_x, psi_y, spectrum = fourier_pairs(m=7)

    regressor = MPEDMD().fit(psi_x, psi_y)

    np.testing.assert_allclose(
        row_operator(regressor), np.diag(spectrum), rtol=0, atol=1e-12
    )


def test_dictionary_that_vanishes_on_the_data_has_rank_zero():
    # all columns of the triangular factor are zero, so none counts
    with pytest.raises(ValueError, match="rank 0"):
        MPEDMD().fit(np.zeros((6, 3)), np.ones((6, 3)))


def test_sample_weight_that_is_not_a_number_is_rejected():
    psi_x, psi_y, _ = dissipative_pairs()

    with pytest.raises(ValueError, match="weights must be real numbers"):
        MPEDMD().fit(psi_x, psi_y, sample_weight="uniform")


def circle_data_with_a_nearly_repeated_function(n_pairs=60000, noise=1.3e-13):
    """Values of cos, sin and a noisy copy of cos, before and after a rotation.

    The points are equispaced on the circle, and the rotation is by 0.7. Once
    the three columns are scaled to unit norm, the smallest singular value of
    the data is about 0.7 * noise times the largest.
    """
    rng = np.random.default_rng(21)
    theta = 2 * np.pi * np.arange(n_pairs) / n_pairs

    def dictionary(angles):
        noisy = np.cos(angles) + noise * rng.standard_normal(n_pairs)
        return np.column_stack([np.cos(angles), np.sin(angles), noisy])

    return dictionary(theta), dictionary(theta + 0.7)


def test_rank_threshold_grows_with_the_number_of_pairs():
    # Once the columns are scaled to unit norm, a singular value counts as zero
    # below max(n_pairs, n_functions) * eps times the largest. The smallest is
    # about 9e-14 times the largest, far below 60000 * eps = 1.3e-11 but far
    # above 3 * eps = 6.7e-16, the threshold for three functions alone.
    psi_x, psi_y = circle_data_with_a_nearly_repeated_function()

    with pytest.raises(ValueError, match="rank 2"):
        MPEDMD().fit(psi_x, psi_y)


def test_svd_rank_minus_one_drops_a_direction_below_the_threshold_of_many_pairs():
    # The projection drops singular values below max(n_pairs, n_functions) *
    # eps times the largest, so the noisy copy of cos adds no direction. The
    # two directions that remain are well conditioned and give the rotation.
    psi_x, psi_y = circle_data_with_a_nearly_repeated_function()

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        regressor = MPEDMD(svd_rank=-1).fit(psi_x, psi_y)

    assert regressor.ur.shape == (3, 2)
    assert spectrum_distance(regressor.eigenvalues_, np.exp([0.7j, -0.7j])) < 1e-10


def test_thresholds_of_few_pairs_keep_the_nearly_repeated_function():
    # With 60 pairs the thresholds are 60 * eps = 1.3e-14, below the 9e-14 of
    # the data, so the noisy copy of cos counts as a direction of its own. Its
    # small singular value makes the projected fit warn about rounding.
    psi_x, psi_y = circle_data_with_a_nearly_repeated_function(n_pairs=60)

    MPEDMD().fit(psi_x, psi_y)
    with pytest.warns(UserWarning, match="span a factor"):
        regressor = MPEDMD(svd_rank=-1).fit(psi_x, psi_y)

    assert regressor.ur.shape == (3, 3)


def rotation_trajectory_that_does_not_close(n_steps, theta=0.3):
    """Trajectory of a rotation by an angle that is not a rational multiple of 2 pi.

    Such a trajectory never closes. The states are computed from their angles
    and not by repeated rotation, so that they stay on the circle up to
    rounding however long the trajectory is. The start is that of
    rotation_trajectory. Returns the trajectory and the angle.
    """
    angles = np.arctan2(0.5, 1.0) + theta * np.arange(n_steps + 1)
    radius = np.hypot(1.0, 0.5)
    return radius * np.column_stack([np.cos(angles), np.sin(angles)]), theta


def largest_one_step_error(model, traj):
    """Largest error of a state component over one step along a trajectory."""
    return np.abs(model.predict(traj[:-1]) - traj[1:]).max()


def pure_tone_over_whole_periods(n_periods=8, n_delays=4, steps_per_period=20):
    """Samples of sin(theta t) for time delays, as a column, and theta.

    The delays consume the first n_delays samples, and the snapshot pairs that
    remain cover whole periods. The samples are computed from the phase within
    a period, so that they repeat exactly, with the rounding errors of a single
    period.
    """
    theta = 2 * np.pi / steps_per_period
    phase = np.arange(n_periods * steps_per_period + n_delays + 1) % steps_per_period
    return np.sin(theta * phase)[:, None], theta


def restored_from_pickle(obj):
    return pickle.loads(pickle.dumps(obj))


@pytest.mark.parametrize("n_steps", [60, 960, 3840])
def test_error_on_a_trajectory_that_does_not_close_falls_like_one_over_m(n_steps):
    # mpEDMD is unitary for the measure of the data. A rotation by 0.3 rad per
    # step never closes, and the measure of its trajectory differs from an
    # invariant one by its two ends, by an amount of order 1/M. Unlike EDMD on
    # the same data, mpEDMD keeps the operator unitary for a measure that is
    # not invariant, so that the error does not vanish. Measured: the largest
    # error times M is 3.8, 4.1 and 4.0.
    traj, _ = rotation_trajectory_that_does_not_close(n_steps)
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=3), regressor=MPEDMD(svd_rank=-1)
    )

    model.fit(traj)

    assert model.A.shape == (7, 7)
    assert 1 < largest_one_step_error(model, traj) * n_steps < 20


@pytest.mark.parametrize("n_steps", [60, 960, 3840])
def test_edmd_is_exact_on_a_trajectory_that_does_not_close(n_steps):
    # The polynomials of degree three on the circle span a space of dimension
    # seven that the rotation maps into itself, so that EDMD on these seven
    # directions is exact for any measure of the data.
    traj, _ = rotation_trajectory_that_does_not_close(n_steps)
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=3), regressor=EDMD(svd_rank=7)
    )

    model.fit(traj)

    np.testing.assert_allclose(model.predict(traj[:-1]), traj[1:], atol=1e-10)


@pytest.mark.parametrize("n_steps", [60, 960, 3840])
def test_eigenvalues_on_a_trajectory_that_does_not_close_approach_the_rotation(n_steps):
    # Compared as sets with exp(i k theta), k = -3, ..., 3. Measured: the
    # distance times M squared is 4.6, 3.8 and 4.7, so that the eigenvalues
    # approach those of the rotation faster than the error of one step falls.
    traj, theta = rotation_trajectory_that_does_not_close(n_steps)
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=3), regressor=MPEDMD(svd_rank=-1)
    )

    model.fit(traj)

    assert model.A.shape == (7, 7)
    spectrum = np.exp(1j * theta * np.arange(-3, 4))
    assert spectrum_distance(model.lamda_array, spectrum) * n_steps**2 < 50


def test_modes_and_measurement_matrix_reconstruct_the_state_on_the_circle():
    # The retained directions span the polynomials of degree at most three on
    # the circle, among them the state, so that the eigenfunctions and the
    # retained coordinates both determine the state there, also at points that
    # are not in the data.
    traj, _, _ = rotation_trajectory()
    angles = np.random.default_rng(0).uniform(0, 2 * np.pi, 5)
    new = np.hypot(1.0, 0.5) * np.column_stack([np.cos(angles), np.sin(angles)])
    states = np.vstack([traj, new]).T
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=3), regressor=MPEDMD(svd_rank=-1)
    )

    model.fit(traj)

    # W @ psi is complex, and the comparison includes its imaginary part
    np.testing.assert_allclose(model.W @ model.psi(states), states, atol=1e-10)
    np.testing.assert_allclose(model.C @ model.phi(states), states, atol=1e-10)


def test_modes_reconstruct_the_state_for_an_independent_dictionary_without_svd_rank():
    # Without svd_rank the coefficients of the eigenfunctions are the inverse
    # of the eigenvectors, so that the modes recover the state at any point.
    _, a, _ = rotation_trajectory()
    rng = np.random.default_rng(4)
    x = rng.uniform(-1, 1, (60, 2))
    states = np.vstack([x, rng.uniform(-1, 1, (5, 2))]).T
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=2), regressor=MPEDMD()
    )

    model.fit(x, x @ a.T)

    np.testing.assert_allclose(model.W @ model.psi(states), states, atol=1e-10)
    np.testing.assert_allclose(model.C @ model.phi(states), states, atol=1e-10)


def test_time_delays_of_a_pure_tone_give_its_frequency_with_svd_rank():
    # Five delay coordinates of sin(theta t) span only sin(theta t) and
    # cos(theta t). The snapshot pairs cover whole periods, so that their
    # measure is invariant and mpEDMD reproduces the tone exactly.
    signal, theta = pure_tone_over_whole_periods(n_delays=4)
    model = pk.Koopman(
        observables=pk.observables.TimeDelay(delay=1, n_delays=4),
        regressor=MPEDMD(svd_rank=-1),
    )

    model.fit(signal)

    assert model.A.shape == (2, 2)
    spectrum = np.exp([1j * theta, -1j * theta])
    assert spectrum_distance(model.lamda_array, spectrum) < 1e-10
    # with four delays the first prediction is that of signal[5]
    np.testing.assert_allclose(model.predict(signal[:-1]), signal[5:], atol=1e-10)


def test_time_delays_of_a_pure_tone_give_the_rank_error_naming_svd_rank():
    # The five delay coordinates of a tone span only two directions.
    signal, _ = pure_tone_over_whole_periods()
    model = pk.Koopman(
        observables=pk.observables.TimeDelay(delay=1, n_delays=4), regressor=MPEDMD()
    )

    with pytest.raises(ValueError, match="rank 2 on the data.*svd_rank"):
        model.fit(signal)


@pytest.mark.parametrize(
    "observables",
    [
        pk.observables.RadialBasisFunction(
            n_centers=3, centers=np.array([[0.5, -0.5, 0.0], [0.0, 0.5, -0.5]])
        ),
        pk.observables.RandomFourierFeatures(gamma=0.5, D=2, random_state=1),
    ],
    ids=["radial-basis-functions", "random-fourier-features"],
)
def test_radial_basis_and_random_fourier_observables_predict_the_rotation(observables):
    # The state functions span a space that the rotation maps into itself, and
    # over full periods the measure of the data is invariant. mpEDMD then keeps
    # the rotation on that space, so that the predicted state is exact,
    # although the whole dictionary does not span an invariant space.
    traj, _, _ = rotation_trajectory()
    model = pk.Koopman(observables=observables, regressor=MPEDMD())

    model.fit(traj)

    np.testing.assert_allclose(np.abs(model.lamda_array), 1.0, atol=1e-12)
    prediction = model.predict(traj[:-1])
    assert prediction.shape == (40, 2)
    np.testing.assert_allclose(prediction, traj[1:], atol=1e-10)


@pytest.mark.parametrize("svd_rank", [None, 3])
@pytest.mark.parametrize(
    "copier", [copy.deepcopy, restored_from_pickle], ids=["deepcopy", "pickle"]
)
def test_copied_mpedmd_gives_identical_attributes_and_predictions(copier, svd_rank):
    # A copy holds the same arrays, so that it computes the same values. Values
    # that are computed again are compared up to rounding, because a BLAS may
    # round differently for arrays at other addresses.
    psi_x, psi_y, w = dissipative_pairs()
    regressor = MPEDMD(svd_rank=svd_rank).fit(psi_x, psi_y, sample_weight=w)

    copied = copier(regressor)

    names = ["coef_", "state_matrix_", "eigenvalues_", "eigenvectors_", "ur"]
    for name in names + ["unnormalized_modes", "n_samples_", "n_input_features_"]:
        np.testing.assert_array_equal(getattr(copied, name), getattr(regressor, name))
    for method in ("predict", "_compute_psi", "_compute_phi"):
        data = psi_x if method == "predict" else psi_x.T
        np.testing.assert_allclose(
            getattr(copied, method)(data),
            getattr(regressor, method)(data),
            rtol=1e-12,
            atol=1e-12,
        )


@pytest.mark.parametrize(
    "copier", [copy.deepcopy, restored_from_pickle], ids=["deepcopy", "pickle"]
)
def test_copied_koopman_model_gives_identical_results(copier):
    # A copy holds the same arrays, so that it computes the same values. Values
    # that are computed again are compared up to rounding, because a BLAS may
    # round differently for arrays at other addresses.
    traj, _, _ = rotation_trajectory()
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=3), regressor=MPEDMD(svd_rank=-1)
    ).fit(traj)

    copied = copier(model)

    for name in ("A", "ur", "lamda_array"):
        np.testing.assert_array_equal(getattr(copied, name), getattr(model, name))
    computed = [
        (copied.C, model.C),
        (copied.W, model.W),
        (copied.predict(traj), model.predict(traj)),
        (copied.psi(traj.T), model.psi(traj.T)),
        (copied.phi(traj.T), model.phi(traj.T)),
        (copied.simulate(traj[0], n_steps=5), model.simulate(traj[0], n_steps=5)),
    ]
    for got, want in computed:
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("model_class", [pk.Koopman, pk.KoopmanContinuous])
def test_continuous_time_eigenvalues_are_plus_and_minus_i_theta_over_dt(model_class):
    # The discrete eigenvalues have modulus one, so that their logarithms have
    # no real part. KoopmanContinuous fits as Koopman does.
    traj, _, theta = rotation_trajectory()
    model = model_class(regressor=MPEDMD())

    model.fit(traj, dt=0.05)

    eigenvalues = model.continuous_lamda_array
    assert spectrum_distance(eigenvalues, np.array([1j, -1j]) * theta / 0.05) < 1e-8
    np.testing.assert_allclose(eigenvalues.real, 0.0, atol=1e-10)


def test_continuous_time_eigenvalues_with_polynomials_are_i_k_theta_over_dt():
    # 3 theta is below pi, so that the logarithm of exp(i k theta) is i k theta
    traj, _, theta = rotation_trajectory()
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=3), regressor=MPEDMD(svd_rank=-1)
    )

    model.fit(traj, dt=0.05)

    eigenvalues = model.continuous_lamda_array
    assert eigenvalues.shape == (7,)
    want = 1j * theta * np.arange(-3, 4) / 0.05
    assert spectrum_distance(eigenvalues, want) < 1e-8
    np.testing.assert_allclose(eigenvalues.real, 0.0, atol=1e-10)


def test_continuous_time_eigenvalues_of_a_contracting_spiral_are_imaginary():
    # EDMD would return 0.9 times the rotation, whose continuous-time
    # eigenvalues have the real part log(0.9) / dt. mpEDMD replaces it by a
    # matrix that is unitary in the inner product of the data, so that its
    # eigenvalues have modulus one.
    traj, _, _ = rotation_trajectory()
    spiral = 0.9 ** np.arange(len(traj))[:, None] * traj
    model = pk.Koopman(regressor=MPEDMD())

    model.fit(spiral, dt=0.05)

    np.testing.assert_allclose(model.continuous_lamda_array.real, 0.0, atol=1e-10)
