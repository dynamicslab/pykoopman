"""Tests for the ResDMD functions that work on lifted snapshot matrices."""
from __future__ import annotations

import pathlib

import numpy as np
import pykoopman as pk
import pytest
import scipy.linalg
from pykoopman.spectral import eigenpair_residuals
from pykoopman.spectral import galerkin_matrices
from pykoopman.spectral import pseudospectrum
from pykoopman.spectral import pseudospectrum_from_matrices

REPOSITORY = pathlib.Path(__file__).parents[2]


def test_spectral_is_listed_as_a_public_subpackage():
    assert "spectral" in pk.__all__
    assert "MPEDMD" in pk.regression.__all__


def test_third_party_notice_covers_the_ported_routines():
    notice = (REPOSITORY / "LICENSE-THIRD-PARTY").read_text(encoding="utf-8")

    for expected in (
        "MIT License",
        "Copyright (c) 2026 Matthew Colbrook",
        "MColbrook/spectralcomputations",
        "KoopPseudoSpecQR.m",
        "KoopPseudoSpec.m",
        "mpEDMDqr.m",
    ):
        assert expected in notice


def random_complex_data(m=60, n=5, seed=0):
    """Random complex dictionary values at m snapshot pairs, with weights."""
    rng = np.random.default_rng(seed)
    psi_x = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    psi_y = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    weights = rng.uniform(0.5, 1.5, m)
    return psi_x, psi_y, weights


def random_pairs(k=3, n=5, seed=5):
    """Arbitrary candidate eigenvalues and coefficient vectors."""
    rng = np.random.default_rng(seed)
    lam = rng.standard_normal(k) + 1j * rng.standard_normal(k)
    coef = rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))
    return lam, coef


def linear_map_data(m=40, seed=1):
    """Snapshots of x -> a x, with the state itself as the dictionary."""
    rng = np.random.default_rng(seed)
    a = np.array([[0.9, 0.2], [-0.1, 0.8]])
    x = rng.uniform(-1, 1, (m, 2))
    return x, x @ a.T, a


def shifted_form(g_mat, a_mat, l_mat, z):
    """L - z A^H - conj(z) A + |z|^2 G, the matrix of the squared residual."""
    return l_mat - z * a_mat.conj().T - np.conj(z) * a_mat + abs(z) ** 2 * g_mat


def circle_rotation_data(mix, m=32, alpha=0.7):
    """Rotation of the circle by alpha with the dictionary exp(i k theta).

    On equispaced points the Gram matrix is the identity and the Koopman
    matrix is diagonal with the entries exp(i k alpha). With ``mix`` the
    dictionary is multiplied by a fixed complex matrix, which keeps its span
    and makes all matrices complex and full.

    Returns psi_x, psi_y, the eigenvalues and the mixing matrix.
    """
    theta = 2 * np.pi * np.arange(m) / m
    wavenumbers = np.arange(-3, 4)
    mixing = np.eye(7, dtype=complex)
    if mix:
        rng = np.random.default_rng(11)
        mixing = rng.standard_normal((7, 7)) + 1j * rng.standard_normal((7, 7))
    psi_x = np.exp(1j * np.outer(theta, wavenumbers)) @ mixing
    psi_y = np.exp(1j * np.outer(theta + alpha, wavenumbers)) @ mixing
    return psi_x, psi_y, np.exp(1j * wavenumbers * alpha), mixing


@pytest.mark.parametrize("mix", [False, True], ids=["fourier", "mixed"])
def test_circle_rotation_has_known_pseudospectrum(mix):
    # the operator is normal, so the residual at z is the distance to the spectrum
    psi_x, psi_y, spectrum, _ = circle_rotation_data(mix)
    z = np.array([0.3 + 0.2j, -1.1, 0.5j, 1.4 - 0.3j])
    want = np.min(np.abs(z[:, None] - spectrum[None, :]), axis=1)

    from_data = pseudospectrum(psi_x, psi_y, z)
    from_matrices = pseudospectrum_from_matrices(*galerkin_matrices(psi_x, psi_y), z)

    np.testing.assert_allclose(from_data, want, rtol=1e-10)
    np.testing.assert_allclose(from_matrices, want, rtol=1e-9)


@pytest.mark.parametrize("mix", [False, True], ids=["fourier", "mixed"])
def test_circle_rotation_has_known_eigenpair_residuals(mix):
    # for the eigenfunction exp(i k theta), res(z, g) = |exp(i k alpha) - z|
    psi_x, psi_y, spectrum, mixing = circle_rotation_data(mix)
    coefficients = np.linalg.inv(mixing)
    z = 0.4 - 0.3j

    exact = eigenpair_residuals(psi_x, psi_y, spectrum, coefficients)
    shifted = eigenpair_residuals(psi_x, psi_y, np.full(7, z), coefficients)

    assert np.all(exact < 1e-12)
    np.testing.assert_allclose(shifted, np.abs(spectrum - z), rtol=1e-10)


def test_galerkin_matrices_match_definition():
    psi_x, psi_y, w = random_complex_data()

    g_mat, a_mat, l_mat = galerkin_matrices(psi_x, psi_y, w)

    big_w = np.diag(w)
    np.testing.assert_allclose(g_mat, psi_x.conj().T @ big_w @ psi_x, rtol=1e-13)
    np.testing.assert_allclose(a_mat, psi_x.conj().T @ big_w @ psi_y, rtol=1e-13)
    np.testing.assert_allclose(l_mat, psi_y.conj().T @ big_w @ psi_y, rtol=1e-13)
    np.testing.assert_allclose(g_mat, g_mat.conj().T, atol=1e-13)
    np.testing.assert_allclose(l_mat, l_mat.conj().T, atol=1e-13)


def test_default_weights_are_uniform():
    psi_x, psi_y, _ = random_complex_data()
    m = psi_x.shape[0]

    default = galerkin_matrices(psi_x, psi_y)

    for weights in (np.full(m, 1 / m), 1 / m):
        for got, want in zip(galerkin_matrices(psi_x, psi_y, weights), default):
            np.testing.assert_allclose(got, want, rtol=1e-13)


def test_real_data_gives_real_matrices():
    x, y, _ = linear_map_data()

    for matrix in galerkin_matrices(x, y):
        assert np.isrealobj(matrix)


def test_exact_eigenpairs_have_zero_residual():
    x, y, a = linear_map_data()
    # psi_x K = psi_y holds exactly with K = a^T, so right eigenvectors of a^T
    # are coefficient vectors of exact Koopman eigenfunctions.
    lam, vec = np.linalg.eig(a.T)

    res = eigenpair_residuals(x, y, lam, vec)

    assert res.shape == (2,)
    assert np.all(res < 1e-12)


def test_residual_matches_matrix_formula():
    psi_x, psi_y, w = random_complex_data()
    lam, coef = random_pairs()
    g_mat, a_mat, l_mat = galerkin_matrices(psi_x, psi_y, w)
    want = []
    for j in range(lam.size):
        g = coef[:, j]
        h = shifted_form(g_mat, a_mat, l_mat, lam[j])
        want.append(np.sqrt((g.conj() @ h @ g).real / (g.conj() @ g_mat @ g).real))

    res = eigenpair_residuals(psi_x, psi_y, lam, coef, w)

    np.testing.assert_allclose(res, want, rtol=1e-8)


def test_residual_ignores_scaling_of_weights_and_coefficients():
    psi_x, psi_y, w = random_complex_data()
    lam, coef = random_pairs()
    base = eigenpair_residuals(psi_x, psi_y, lam, coef, w)

    rescaled_weights = eigenpair_residuals(psi_x, psi_y, lam, coef, 7.0 * w)
    rescaled_coef = eigenpair_residuals(psi_x, psi_y, lam, coef * (2 - 3j), w)

    np.testing.assert_allclose(rescaled_weights, base, rtol=1e-12)
    np.testing.assert_allclose(rescaled_coef, base, rtol=1e-12)


def test_uniform_residual_matches_official_inline_formula():
    # K = PX\PY; [V,LAM] = eig(K); R = vecnorm(PY*V-PX*V*diag(LAM))./vecnorm(PX*V)
    psi_x, psi_y, _ = random_complex_data()
    k = np.linalg.lstsq(psi_x, psi_y, rcond=None)[0]
    lam, vec = np.linalg.eig(k)
    px_v = psi_x @ vec
    want = np.linalg.norm(psi_y @ vec - px_v * lam, axis=0) / np.linalg.norm(
        px_v, axis=0
    )

    res = eigenpair_residuals(psi_x, psi_y, lam, vec)

    np.testing.assert_allclose(res, want, rtol=1e-12)


def test_single_pair_may_be_a_scalar_and_a_vector():
    psi_x, psi_y, w = random_complex_data()
    lam, coef = random_pairs()

    res = eigenpair_residuals(psi_x, psi_y, lam[0], coef[:, 0], w)

    assert res.shape == (1,)
    np.testing.assert_allclose(
        res, eigenpair_residuals(psi_x, psi_y, lam, coef, w)[:1], rtol=1e-13
    )


def test_pseudospectrum_vanishes_at_exact_eigenvalues():
    x, y, a = linear_map_data()

    at_spectrum = pseudospectrum(x, y, np.linalg.eigvals(a))
    far_away = pseudospectrum(x, y, 3.0)

    assert np.all(at_spectrum < 1e-6)
    assert far_away > 1.0


def test_pseudospectrum_is_minimum_over_coefficients():
    psi_x, psi_y, w = random_complex_data()
    z = np.array([0.3 + 0.2j, -1.0, 0.5j])
    g_mat, a_mat, l_mat = galerkin_matrices(psi_x, psi_y, w)
    want = []
    for point in z:
        h = shifted_form(g_mat, a_mat, l_mat, point)
        smallest = scipy.linalg.eigh((h + h.conj().T) / 2, g_mat, eigvals_only=True)[0]
        want.append(np.sqrt(smallest))

    res = pseudospectrum(psi_x, psi_y, z, w)

    np.testing.assert_allclose(res, want, rtol=1e-6)


def test_pseudospectrum_never_exceeds_eigenpair_residual():
    psi_x, psi_y, w = random_complex_data()
    sw = np.sqrt(w)[:, None]
    k = np.linalg.lstsq(sw * psi_x, sw * psi_y, rcond=None)[0]
    lam, vec = np.linalg.eig(k)

    of_pairs = eigenpair_residuals(psi_x, psi_y, lam, vec, w)
    minimal = pseudospectrum(psi_x, psi_y, lam, w)

    assert np.all(minimal <= of_pairs * (1 + 1e-8) + 1e-10)


def test_pseudospectrum_keeps_shape_of_z():
    psi_x, psi_y, w = random_complex_data()
    grid = np.linspace(-1, 1, 4)[:, None] + 1j * np.linspace(-1, 1, 3)[None, :]

    on_grid = pseudospectrum(psi_x, psi_y, grid, w)
    at_point = pseudospectrum(psi_x, psi_y, grid[1, 2], w)
    of_list = pseudospectrum(psi_x, psi_y, [0.1, 0.2j], w)

    assert on_grid.shape == (4, 3)
    assert np.isrealobj(on_grid)
    assert np.shape(at_point) == ()
    assert of_list.shape == (2,)
    np.testing.assert_allclose(on_grid[1, 2], at_point, rtol=1e-13)


def test_pseudoeigenfunctions_attain_the_residual():
    psi_x, psi_y, w = random_complex_data()
    z = np.array([0.3 + 0.2j, -0.4j])

    res, coef = pseudospectrum(psi_x, psi_y, z, w, return_eigenfunctions=True)

    assert coef.shape == (5, 2)
    np.testing.assert_allclose(
        eigenpair_residuals(psi_x, psi_y, z, coef, w), res, rtol=1e-7
    )
    norms = np.linalg.norm(np.sqrt(w)[:, None] * (psi_x @ coef), axis=0)
    np.testing.assert_allclose(norms, 1.0, rtol=1e-12)


def test_matrix_form_agrees_with_data_form():
    psi_x, psi_y, w = random_complex_data()
    z = np.array([0.3 + 0.2j, -1.0, 0.5j, 0.0])
    g_mat, a_mat, l_mat = galerkin_matrices(psi_x, psi_y, w)

    res = pseudospectrum_from_matrices(g_mat, a_mat, l_mat, z)
    res_vec, coef = pseudospectrum_from_matrices(
        g_mat, a_mat, l_mat, z, return_eigenfunctions=True
    )

    np.testing.assert_allclose(res, pseudospectrum(psi_x, psi_y, z, w), rtol=1e-8)
    np.testing.assert_allclose(res_vec, res, rtol=1e-13)
    np.testing.assert_allclose(
        eigenpair_residuals(psi_x, psi_y, z, coef, w), res, rtol=1e-6
    )


def test_matrix_form_keeps_shape_of_z():
    psi_x, psi_y, w = random_complex_data()
    g_mat, a_mat, l_mat = galerkin_matrices(psi_x, psi_y, w)
    grid = np.linspace(-1, 1, 4)[:, None] + 1j * np.linspace(-1, 1, 3)[None, :]

    assert pseudospectrum_from_matrices(g_mat, a_mat, l_mat, grid).shape == (4, 3)


def test_rank_deficient_dictionary_is_rejected():
    psi_x, psi_y, w = random_complex_data()
    twice_x = np.column_stack([psi_x, psi_x[:, 0]])
    twice_y = np.column_stack([psi_y, psi_y[:, 0]])

    with pytest.raises(ValueError, match="rank 5"):
        pseudospectrum(twice_x, twice_y, [0.5], w)


def test_fewer_pairs_than_functions_are_rejected():
    psi_x, psi_y, _ = random_complex_data()

    with pytest.raises(ValueError, match="at least as many snapshot pairs"):
        pseudospectrum(psi_x[:3], psi_y[:3], [0.5])


@pytest.mark.parametrize(
    "make_weights",
    [
        lambda m: np.ones(m - 1),
        lambda m: np.r_[0.0, np.ones(m - 1)],
        lambda m: -np.ones(m),
        lambda m: np.r_[np.nan, np.ones(m - 1)],
        lambda m: np.ones((m, 1)),
        lambda m: -1.0,
        lambda m: np.inf,
    ],
    ids=[
        "wrong-length",
        "zero-entry",
        "negative",
        "nan",
        "two-dimensional",
        "negative-scalar",
        "infinite-scalar",
    ],
)
def test_bad_weights_are_rejected(make_weights):
    psi_x, psi_y, _ = random_complex_data()

    with pytest.raises(ValueError, match="weights"):
        galerkin_matrices(psi_x, psi_y, make_weights(psi_x.shape[0]))


def test_bad_shapes_are_rejected():
    psi_x, psi_y, w = random_complex_data()
    lam, coef = random_pairs()
    g_mat, a_mat, l_mat = galerkin_matrices(psi_x, psi_y, w)

    with pytest.raises(ValueError, match="same shape"):
        galerkin_matrices(psi_x, psi_y[:, :4])
    with pytest.raises(ValueError, match="2-D"):
        galerkin_matrices(psi_x[:, 0], psi_y[:, 0])
    with pytest.raises(ValueError, match="coefficients"):
        eigenpair_residuals(psi_x, psi_y, lam, coef[:4], w)
    with pytest.raises(ValueError, match="eigenvalues"):
        eigenpair_residuals(psi_x, psi_y, lam[:2], coef, w)
    with pytest.raises(ValueError, match="square"):
        pseudospectrum_from_matrices(g_mat[:, :4], a_mat, l_mat, [0.5])


def test_non_finite_data_is_rejected():
    psi_x, psi_y, w = random_complex_data()
    psi_x[3, 1] = np.nan

    with pytest.raises(ValueError, match="finite"):
        pseudospectrum(psi_x, psi_y, [0.5], w)


def test_function_that_vanishes_on_the_data_is_rejected():
    psi_x, psi_y, w = random_complex_data()

    with pytest.raises(ValueError, match="vanishes"):
        eigenpair_residuals(psi_x, psi_y, [0.5], np.zeros(5), w)


def test_pseudospectrum_does_not_depend_on_the_scaling_of_the_dictionary():
    psi_x, psi_y, w = random_complex_data()
    scale = np.array([1.0, 1e6, 1e12, 1e18, 1e-6])
    z = np.array([0.3 + 0.2j, -1.0, 0.5j])

    scaled = pseudospectrum(psi_x * scale, psi_y * scale, z, w)

    np.testing.assert_allclose(scaled, pseudospectrum(psi_x, psi_y, z, w), rtol=1e-9)


def test_scaled_duplicate_of_a_function_is_rejected():
    psi_x, psi_y, w = random_complex_data()
    twice_x = np.column_stack([psi_x, 1e12 * psi_x[:, 0]])
    twice_y = np.column_stack([psi_y, 1e12 * psi_y[:, 0]])

    with pytest.raises(ValueError, match="rank 5"):
        pseudospectrum(twice_x, twice_y, [0.5], w)


def test_function_that_is_zero_on_the_snapshots_is_rejected():
    psi_x, psi_y, w = random_complex_data()
    psi_x[:, 2] = 0.0

    with pytest.raises(ValueError, match="rank 4"):
        pseudospectrum(psi_x, psi_y, [0.5], w)


def test_nearly_dependent_dictionary_is_accepted():
    # independent to one part in 1e10: badly conditioned, not rank deficient
    psi_x, psi_y, w = random_complex_data()
    noise = np.random.default_rng(8).standard_normal((2, psi_x.shape[0]))
    near_x = np.column_stack([psi_x, psi_x[:, 0] + 1e-10 * noise[0]])
    near_y = np.column_stack([psi_y, psi_y[:, 0] + 1e-10 * noise[1]])

    res = pseudospectrum(near_x, near_y, [0.5], w)

    assert np.all(np.isfinite(res))


def test_matrix_form_rejects_a_singular_gram_matrix():
    psi_x, psi_y, w = random_complex_data()
    twice_x = np.column_stack([psi_x, psi_x[:, 0]])
    twice_y = np.column_stack([psi_y, psi_y[:, 0]])
    matrices = galerkin_matrices(twice_x, twice_y, w)

    with pytest.raises(ValueError, match="singular"):
        pseudospectrum_from_matrices(*matrices, [0.5])


@pytest.mark.parametrize(
    "gram", [np.zeros((3, 3)), -np.eye(3)], ids=["zero", "negative"]
)
def test_matrix_form_rejects_a_gram_matrix_that_is_not_positive_definite(gram):
    with pytest.raises(ValueError, match="positive definite"):
        pseudospectrum_from_matrices(gram, np.eye(3), np.eye(3), [0.5])


def test_matrix_form_rejects_non_finite_matrices():
    psi_x, psi_y, w = random_complex_data()
    g_mat, a_mat, l_mat = galerkin_matrices(psi_x, psi_y, w)
    a_mat[0, 1] = np.nan

    with pytest.raises(ValueError, match="finite"):
        pseudospectrum_from_matrices(g_mat, a_mat, l_mat, [0.5])


def test_matrix_form_does_not_depend_on_the_scaling_of_the_dictionary():
    psi_x, psi_y, w = random_complex_data()
    scale = np.array([1.0, 1e3, 1e6, 1e-3, 1e-6])
    z = np.array([0.3 + 0.2j, -1.0, 0.5j])
    reference = pseudospectrum_from_matrices(*galerkin_matrices(psi_x, psi_y, w), z)

    scaled = pseudospectrum_from_matrices(
        *galerkin_matrices(psi_x * scale, psi_y * scale, w), z
    )

    np.testing.assert_allclose(scaled, reference, rtol=1e-8)


def test_matrix_form_regularization_follows_the_reference():
    # KoopPseudoSpec regularizes G by reg_param times its 2-norm
    psi_x, psi_y, w = random_complex_data()
    norms = np.linalg.norm(np.sqrt(w)[:, None] * psi_x, axis=0)
    g_mat, a_mat, l_mat = galerkin_matrices(psi_x / norms, psi_y / norms, w)
    z = np.array([0.3 + 0.2j, -1.0, 0.5j])
    reg = 1e-2
    values, basis = np.linalg.eigh(g_mat + np.linalg.norm(g_mat, 2) * reg * np.eye(5))
    inv_sqrt = (basis / np.sqrt(values)) @ basis.conj().T
    want = []
    for point in z:
        h = inv_sqrt @ shifted_form(g_mat, a_mat, l_mat, point) @ inv_sqrt
        want.append(np.sqrt(np.linalg.eigvalsh((h + h.conj().T) / 2)[0]))

    res = pseudospectrum_from_matrices(g_mat, a_mat, l_mat, z, reg_param=reg)

    np.testing.assert_allclose(res, want, rtol=1e-10)
    default = pseudospectrum_from_matrices(g_mat, a_mat, l_mat, z)
    assert np.max(np.abs(res - default)) > 1e-4
