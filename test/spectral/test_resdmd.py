"""Tests for the ResDMD functions that work on lifted snapshot matrices."""
from __future__ import annotations

import pathlib
import warnings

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
        lambda m: "uniform",
        lambda m: [1j] * m,
    ],
    ids=[
        "wrong-length",
        "zero-entry",
        "negative",
        "nan",
        "two-dimensional",
        "negative-scalar",
        "infinite-scalar",
        "text",
        "complex-numbers",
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
    with pytest.raises(ValueError, match="square matrices of the same size"):
        pseudospectrum_from_matrices(g_mat[:, :4], a_mat[:, :4], l_mat[:, :4], [0.5])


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


def gram_matrix_with_nearly_parallel_functions(d, n_parallel=12, n_functions=24):
    """Unit-diagonal G in which the first n_parallel functions are parallel up to d.

    Its eigenvalues are d, n_parallel - 1 times, n_parallel - (n_parallel - 1) d,
    and 1.
    """
    g_mat = np.eye(n_functions)
    g_mat[:n_parallel, :n_parallel] = 1.0 - d
    np.fill_diagonal(g_mat, 1.0)
    return g_mat


def test_matrix_form_rejects_a_gram_matrix_singular_to_n_eps_times_its_norm():
    # G counts as singular when its smallest eigenvalue d is at most n eps times
    # its largest, here 24 eps times about 12, which is three times d = 96 eps.
    # A threshold of 24 eps alone, or 24 eps divided by the largest eigenvalue,
    # would accept G.
    g_mat = gram_matrix_with_nearly_parallel_functions(96 * np.finfo(float).eps)

    with pytest.raises(ValueError, match="numerically singular"):
        pseudospectrum_from_matrices(g_mat, g_mat, g_mat, [0.5])


def test_matrix_form_accepts_a_gram_matrix_above_the_singularity_threshold():
    # d = 1152 eps lies four times above the threshold of about 288 eps
    g_mat = gram_matrix_with_nearly_parallel_functions(1152 * np.finfo(float).eps)

    res = pseudospectrum_from_matrices(g_mat, g_mat, g_mat, [0.5])

    assert np.isfinite(res).all()


def test_singular_gram_matrix_message_gives_the_eigenvalues_after_scaling():
    # Two equal functions of norm 3. Scaled to a unit diagonal, G has the
    # eigenvalues 0 and 2, and the message reports these.
    g_mat = np.full((2, 2), 9.0)

    with pytest.raises(ValueError, match=r"to 2\. "):
        pseudospectrum_from_matrices(g_mat, g_mat, g_mat, [0.5])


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


@pytest.mark.parametrize("flat", [0, 1], ids=["psi_x", "psi_y"])
def test_one_dimensional_data_next_to_two_dimensional_data_are_rejected(flat):
    # the message is about the dimensions, not about shapes that differ
    data = list(random_complex_data()[:2])
    data[flat] = data[flat][:, 0]

    with pytest.raises(ValueError, match="must be 2-D arrays"):
        galerkin_matrices(*data)


@pytest.mark.parametrize(
    "values",
    [
        np.array([["a", "b"], ["c", "d"]]),
        np.array([[1.0, None], [0.0, 1.0]], dtype=object),
        np.array([["2020-01-01", "2020-01-02"], ["2020-01-03", "2020-01-04"]], "M8[D]"),
    ],
    ids=["strings", "missing-entry", "dates"],
)
def test_data_that_are_not_numbers_are_rejected(values):
    # numpy promotes strings to text and keeps None in an array of objects,
    # while dates have no common type with floats at all. All three give the
    # same message.
    with pytest.raises(ValueError, match="real or complex numbers"):
        galerkin_matrices(values, values)


def test_as_many_pairs_as_functions_are_accepted():
    # Seven Fourier modes are orthonormal on seven equispaced points, so the
    # residual at z is still the distance to the spectrum.
    psi_x, psi_y, spectrum, _ = circle_rotation_data(True, m=7)
    z = np.array([0.3 + 0.2j, -1.1, 0.5j, 1.4 - 0.3j])
    want = np.min(np.abs(z[:, None] - spectrum[None, :]), axis=1)

    res = pseudospectrum(psi_x, psi_y, z)

    np.testing.assert_allclose(res, want, rtol=1e-10)


def test_dictionary_that_vanishes_on_the_data_has_rank_zero():
    # all columns of the triangular factor are zero, so none counts
    with pytest.raises(ValueError, match="rank 0"):
        pseudospectrum(np.zeros((6, 3)), np.ones((6, 3)), [0.5])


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
        pseudospectrum(psi_x, psi_y, [0.5])


def test_rank_threshold_of_few_pairs_keeps_the_nearly_repeated_function():
    # with 60 pairs the threshold is 60 * eps = 1.3e-14, below the 9e-14 of the data
    psi_x, psi_y = circle_data_with_a_nearly_repeated_function(n_pairs=60)

    res = pseudospectrum(psi_x, psi_y, [0.5])

    assert np.all(np.isfinite(res))


def test_single_dictionary_function_has_known_pseudospectrum():
    # Column 5 of the Fourier dictionary is exp(2 i theta), which the rotation
    # multiplies by exp(2 i alpha), so res(z, g) = |exp(2 i alpha) - z| for
    # every coefficient g.
    psi_x, psi_y, spectrum, _ = circle_rotation_data(mix=False)
    one_x, one_y = psi_x[:, 5:6], psi_y[:, 5:6]
    z = np.array([0.3 + 0.2j, -1.1, 0.5j])

    res = pseudospectrum(one_x, one_y, z)
    res_vec, coef = pseudospectrum(one_x, one_y, z, return_eigenfunctions=True)

    np.testing.assert_allclose(res, np.abs(spectrum[5] - z), rtol=1e-12)
    np.testing.assert_allclose(res_vec, res, rtol=1e-12)
    assert coef.shape == (1, 3)


def test_matrix_form_of_a_single_dictionary_function_has_known_pseudospectrum():
    # Column 5 of the Fourier dictionary, exp(2 i theta), gives G, A and L of
    # shape (1, 1) and the residual |exp(2 i alpha) - z|. The default
    # regularization multiplies it by 1 / sqrt(1 + 1e-14), a relative change of
    # 5e-15.
    psi_x, psi_y, spectrum, _ = circle_rotation_data(mix=False)
    matrices = galerkin_matrices(psi_x[:, 5:6], psi_y[:, 5:6])
    z = np.array([0.3 + 0.2j, -1.1, 0.5j])

    res = pseudospectrum_from_matrices(*matrices, z)
    res_vec, coef = pseudospectrum_from_matrices(
        *matrices, z, return_eigenfunctions=True
    )

    np.testing.assert_allclose(res, np.abs(spectrum[5] - z), rtol=1e-10)
    np.testing.assert_allclose(res_vec, res, rtol=1e-12)
    assert coef.shape == (1, 3)


def test_negative_smallest_eigenvalue_gives_zero_residual():
    # Rounding can make the smallest eigenvalue of the shifted matrix slightly
    # negative near an exact eigenvalue. Here L has the eigenvalue -1e-12, so
    # the residual at z = 0 must be zero rather than the square root of a
    # negative number, while at z = 2 the smallest eigenvalue is close to 4.
    # Neither return mode should emit a warning of any kind.
    g_mat, a_mat, l_mat = np.eye(2), np.zeros((2, 2)), np.diag([-1e-12, 1.0])
    z = np.array([0.0, 2.0])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = pseudospectrum_from_matrices(g_mat, a_mat, l_mat, z)
        res_vec, _ = pseudospectrum_from_matrices(
            g_mat, a_mat, l_mat, z, return_eigenfunctions=True
        )

    assert res[0] == 0.0
    assert res_vec[0] == 0.0
    np.testing.assert_allclose(res[1], 2.0, rtol=1e-10)
    np.testing.assert_allclose(res_vec[1], 2.0, rtol=1e-10)


def test_matrix_form_regularization_defaults_to_1e_14():
    # An invariant dictionary, A = lam G and L = G, with two functions that
    # nearly coincide, so that G has the eigenvalues d and 2 - d. G is still
    # accepted, because d is about 300 times n eps (2 - d). Regularization by
    # reg_param (2 - d) turns the residual |lam - z| into
    # |lam - z| sqrt(d / (d + (2 - d) reg_param)), which is 25 percent larger
    # for 1e-14 than for 1e-13.
    d = 3e-13
    g_mat = np.array([[1.0, 1.0 - d], [1.0 - d, 1.0]])
    matrices = (g_mat, np.exp(0.7j) * g_mat, g_mat)
    z = np.array([0.3 + 0.2j, -1.1, 0.5j])
    with_1e_14 = pseudospectrum_from_matrices(*matrices, z, reg_param=1e-14)
    with_1e_13 = pseudospectrum_from_matrices(*matrices, z, reg_param=1e-13)

    default = pseudospectrum_from_matrices(*matrices, z)

    # The default repeats the computation with 1e-14. This G amplifies rounding
    # to about 2e-3 of the residual, far less than the 25 percent that
    # separates the two values of reg_param.
    np.testing.assert_allclose(default, with_1e_14, rtol=0.02)
    assert np.all(np.abs(default / with_1e_13 - 1) > 0.1)


def gaussian_integers(rng, shape):
    """Complex array whose real and imaginary parts are integers from -3 to 3."""
    return rng.integers(-3, 4, shape) + 1j * rng.integers(-3, 4, shape)


def test_matrix_form_uses_only_the_hermitian_parts_of_g_and_l():
    # Integer data with the weight 1 give exact matrices. Adding anti-Hermitian
    # matrices S = T - T^H with integer entries keeps G + S, L + S and their
    # Hermitian parts exact, so the residuals should not change. If L were not
    # symmetrized, its anti-Hermitian part would still cancel later, in the
    # Hermitian part of the shifted matrix, so only a missing symmetrization
    # of G can show here.
    rng = np.random.default_rng(4)
    psi_x = gaussian_integers(rng, (12, 3))
    psi_y = gaussian_integers(rng, (12, 3))
    g_mat, a_mat, l_mat = galerkin_matrices(psi_x, psi_y, 1.0)
    t_g = gaussian_integers(rng, (3, 3))
    t_l = gaussian_integers(rng, (3, 3))
    z = np.array([0.3 + 0.2j, -1.0, 0.5j])
    reference = pseudospectrum_from_matrices(g_mat, a_mat, l_mat, z)

    perturbed = pseudospectrum_from_matrices(
        g_mat + (t_g - t_g.conj().T), a_mat, l_mat + (t_l - t_l.conj().T), z
    )

    np.testing.assert_allclose(perturbed, reference, rtol=1e-12)
