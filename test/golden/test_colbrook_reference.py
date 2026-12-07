"""Comparison with the MATLAB reference code of M. J. Colbrook.

The files ``colbrook/reference_*.mat`` hold inputs together with the output
that the official MATLAB routines gave for them. The files
``colbrook/truncated_*.mat`` hold the output of the official mpEDMD routines
for the same inputs after the dictionary was projected onto leading singular
directions of the weighted data. The Lorenz case stores an observable along a
trajectory, from which the tests build the delay-embedding dictionary of the
reference example, 10^4 snapshot pairs of 500 functions. ``colbrook/README.md``
says how the files were produced. The tests feed the stored inputs to
pykoopman and compare with the stored MATLAB output, so they need no MATLAB.
"""
from __future__ import annotations

import pathlib
import types

import numpy as np
import pykoopman as pk
import pytest
import scipy.io
from pykoopman.regression import EDMD
from pykoopman.regression import MPEDMD
from pykoopman.spectral import eigenpair_residuals
from pykoopman.spectral import galerkin_matrices
from pykoopman.spectral import pseudospectrum
from pykoopman.spectral import pseudospectrum_from_matrices
from pykoopman.spectral import resdmd
from scipy.optimize import linear_sum_assignment

GOLDEN = pathlib.Path(__file__).parent / "colbrook"


def load(name):
    return scipy.io.loadmat(GOLDEN / f"reference_{name}.mat", squeeze_me=True)


@pytest.fixture(scope="module", params=["duffing", "pendulum", "gauss_map"])
def ref(request):
    """One reference case: stored inputs and MATLAB outputs."""
    return load(request.param)


@pytest.fixture(scope="module")
def duffing():
    return load("duffing")


def load_truncated(name):
    return scipy.io.loadmat(GOLDEN / f"truncated_{name}.mat", squeeze_me=True)


@pytest.fixture(scope="module", params=["duffing", "pendulum", "gauss_map"])
def truncated(request):
    """One case: stored inputs, and MATLAB output for the projected dictionary."""
    return load(request.param), load_truncated(request.param)


def delay_pairs(series, n_delays, n_pairs):
    """Delay-embedding dictionary of a scalar series, as the reference builds it.

    Column j of the first matrix holds series[m + j] for the snapshots
    m = 0, ..., n_pairs - 1, and the second matrix is one step later.
    """
    index = np.arange(n_pairs)[:, None] + np.arange(n_delays)[None, :]
    return series[index], series[index + 1]


@pytest.fixture(scope="module")
def lorenz():
    """The Lorenz case: MATLAB output, the delay dictionary, a fitted MPEDMD."""
    ref = load("lorenz")
    n_delays, n_pairs = int(ref["n_delays"]), int(ref["n_pairs"])
    psi_x, psi_y = delay_pairs(ref["g"], n_delays, n_pairs)
    return types.SimpleNamespace(
        ref=ref,
        psi_x=psi_x,
        psi_y=psi_y,
        gram=psi_x.T @ psi_x / n_pairs,
        regressor=MPEDMD().fit(psi_x, psi_y),
    )


@pytest.fixture(scope="module")
def lorenz_truncated(lorenz):
    """MATLAB output for the projected Lorenz dictionary, and the fitted MPEDMD."""
    want = load_truncated("lorenz")
    regressor = MPEDMD(svd_rank=int(want["rank"])).fit(lorenz.psi_x, lorenz.psi_y)
    return want, regressor


def weights(ref):
    """Quadrature weights of a case: a float if uniform, else a vector."""
    w = ref["W"]
    return float(w) if np.ndim(w) == 0 else w


def relative_error(got, want):
    return np.linalg.norm(got - want) / np.linalg.norm(want)


def matched(got, want):
    """Order of the eigenvalues ``got`` that pairs them with ``want``."""
    cost = np.abs(np.asarray(want)[:, None] - np.asarray(got)[None, :])
    rows, cols = linear_sum_assignment(cost)
    return cols[np.argsort(rows)]


def squared_residual_tolerance(ref):
    """Rounding level of the squared residual at each point of z_pts.

    The squared residual is the smallest eigenvalue of a Hermitian matrix of
    norm at most (||C|| + |z|)^2, where C is psi_y in the basis in which the
    Gram matrix is the identity. A backward stable eigensolver gets it to a
    small multiple of the machine precision times that norm.
    """
    w = np.broadcast_to(ref["W"], (ref["PX"].shape[0],))
    sqrt_w = np.sqrt(w)[:, None]
    _, r = np.linalg.qr(sqrt_w * ref["PX"])
    c_norm = np.linalg.norm((sqrt_w * ref["PY"]) @ np.linalg.inv(r), 2)
    return 1e-12 * (c_norm + np.abs(ref["z_pts"])) ** 2


ROUTINES = [("mpEDMDqr", 1e-10, 1e-9), ("mpEDMD", 1e-9, 1e-8)]


def assert_truncated_agreement(regressor, gram, want, routine, tolerance, overlap):
    """Compare a truncated regressor with the output of one mpEDMD routine.

    ``gram`` is the Gram matrix of the full dictionary. Nothing that is
    compared depends on the basis of the retained directions.
    """
    suffix = "" if routine == "mpEDMDqr" else "_gram"
    want_k, want_lam, want_v = (want[key + suffix] for key in ("mpK", "mpLAM", "mpV"))
    ur, basis = regressor.ur, want["V"]
    # the same directions are retained
    assert relative_error(ur.conj() @ ur.T, basis @ basis.conj().T) < 1e-10
    # the same operator on the dictionary
    k = ur.conj() @ regressor.state_matrix_.T @ ur.T
    assert relative_error(k, basis @ want_k @ basis.conj().T) < tolerance
    order = matched(regressor.eigenvalues_, want_lam)
    np.testing.assert_allclose(regressor.eigenvalues_[order], want_lam, atol=tolerance)
    # matched eigenvectors agree up to a factor of modulus one
    coefficients = regressor._compute_psi(np.eye(len(ur))).T[:, order]
    overlaps = np.abs(np.sum(coefficients.conj() * (gram @ basis @ want_v), axis=0))
    np.testing.assert_allclose(overlaps, 1.0, atol=overlap)


def spectral_measure(coefficients, gram, column):
    """Weights of the spectral measure of one dictionary function.

    The eigenvectors in the columns of ``coefficients`` are orthonormal in the
    inner product of the data, so the weights add up to the squared norm of
    the function.
    """
    return np.abs(coefficients.conj().T @ gram[:, column]) ** 2


def test_reference_files_come_from_matlab_r2024b(ref):
    assert str(ref["matlab_version"]).startswith("24.2")


def test_galerkin_matrices(ref):
    g_mat, a_mat, l_mat = galerkin_matrices(ref["PX"], ref["PY"], weights(ref))

    assert relative_error(g_mat, ref["G"]) < 1e-12
    assert relative_error(a_mat, ref["A"]) < 1e-12
    assert relative_error(l_mat, ref["L"]) < 1e-12


def test_default_weights_are_the_uniform_weights_of_the_reference(duffing):
    # the reference examples weight M equally weighted pairs by 1/M each
    matrices = galerkin_matrices(duffing["PX"], duffing["PY"])

    for got, name in zip(matrices, "GAL"):
        assert relative_error(got, duffing[name]) < 1e-12


def test_complex_case_has_a_complex_gram_matrix():
    # so that conjugations in the triangular solves are compared with MATLAB
    gram = load("pendulum")["G"]

    assert np.linalg.norm(gram.imag) > 1e-2 * np.linalg.norm(gram.real)


def test_pseudospectrum_matches_koop_pseudo_spec_qr(ref):
    res = pseudospectrum(ref["PX"], ref["PY"], ref["z_pts"], weights(ref))

    np.testing.assert_allclose(
        res**2,
        np.real(ref["RES_qr"] ** 2),
        rtol=1e-9,
        atol=squared_residual_tolerance(ref).max(),
    )


def test_pseudospectrum_matches_dense_matlab_eigenvalues(ref):
    res = pseudospectrum(ref["PX"], ref["PY"], ref["z_pts"], weights(ref))

    np.testing.assert_allclose(
        res**2,
        np.maximum(ref["RES_qr_dense_sq"], 0.0),
        rtol=1e-9,
        atol=squared_residual_tolerance(ref).max(),
    )


def test_matrix_form_matches_koop_pseudo_spec(ref):
    res = pseudospectrum_from_matrices(ref["G"], ref["A"], ref["L"], ref["z_pts"])

    np.testing.assert_allclose(
        res**2,
        np.real(ref["RES_gal"] ** 2),
        rtol=1e-9,
        atol=squared_residual_tolerance(ref).max(),
    )


def test_matrix_form_matches_dense_matlab_eigenvalues(ref):
    res = pseudospectrum_from_matrices(ref["G"], ref["A"], ref["L"], ref["z_pts"])

    np.testing.assert_allclose(
        res**2,
        np.maximum(ref["RES_gal_dense_sq"], 0.0),
        rtol=1e-9,
        atol=squared_residual_tolerance(ref).max(),
    )


@pytest.mark.parametrize("form", ["qr", "gal"])
def test_pseudoeigenfunctions_match_matlab(ref, form):
    if form == "qr":
        res, coef = pseudospectrum(
            ref["PX"], ref["PY"], ref["z_pts2"], weights(ref), True
        )
    else:
        res, coef = pseudospectrum_from_matrices(
            ref["G"], ref["A"], ref["L"], ref["z_pts2"], return_eigenfunctions=True
        )
    want_res = ref[f"RES2_{form}"]
    want_coef = ref[f"V2_{form}"]

    np.testing.assert_allclose(
        res**2,
        np.real(want_res**2),
        rtol=1e-9,
        atol=squared_residual_tolerance(ref).max(),
    )
    # the functions agree up to a factor of modulus one
    overlap = np.abs(np.sum(coef.conj() * (ref["G"] @ want_coef), axis=0))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-9)


def test_mpedmd_matches_mpedmdqr(ref):
    regressor = MPEDMD().fit(ref["PX"], ref["PY"], sample_weight=weights(ref))

    k = regressor.state_matrix_.T
    assert relative_error(k, ref["mpK"]) < 1e-10
    order = matched(regressor.eigenvalues_, ref["mpLAM"])
    np.testing.assert_allclose(regressor.eigenvalues_[order], ref["mpLAM"], atol=1e-10)
    # matched eigenvectors agree up to a factor of modulus one
    coefficients = regressor._compute_psi(np.eye(k.shape[0])).T[:, order]
    overlap = np.abs(np.sum(coefficients.conj() * (ref["G"] @ ref["mpV"]), axis=0))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-9)


@pytest.mark.parametrize("svd_rank", [-1, 1.0])
def test_mpedmd_with_all_directions_matches_mpedmdqr(ref, svd_rank):
    # The dictionaries of the reference cases have full rank. Keeping all
    # directions then only changes the basis in which the algorithm works, so
    # the operator on the dictionary must be the one of the reference.
    regressor = MPEDMD(svd_rank=svd_rank)
    regressor.fit(ref["PX"], ref["PY"], sample_weight=weights(ref))

    ur = regressor.ur
    k = ur.conj() @ regressor.state_matrix_.T @ ur.T
    assert relative_error(k, ref["mpK"]) < 1e-10
    order = matched(regressor.eigenvalues_, ref["mpLAM"])
    np.testing.assert_allclose(regressor.eigenvalues_[order], ref["mpLAM"], atol=1e-10)
    coefficients = regressor._compute_psi(np.eye(k.shape[0])).T[:, order]
    overlap = np.abs(np.sum(coefficients.conj() * (ref["G"] @ ref["mpV"]), axis=0))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-9)


def test_redundant_dictionary_reproduces_mpedmdqr(ref):
    # Appended linear combinations make the dictionary rank deficient and
    # leave its span unchanged, so svd_rank=-1 must give the eigenpairs and
    # the operator of the reference for the independent functions.
    n_functions = ref["PX"].shape[1]
    combinations = np.random.default_rng(3).standard_normal((n_functions, 3))
    mix = np.hstack([np.eye(n_functions), combinations])
    regressor = MPEDMD(svd_rank=-1)
    regressor.fit(ref["PX"] @ mix, ref["PY"] @ mix, sample_weight=weights(ref))

    ur = regressor.ur
    assert ur.shape == (n_functions + 3, n_functions)
    order = matched(regressor.eigenvalues_, ref["mpLAM"])
    np.testing.assert_allclose(regressor.eigenvalues_[order], ref["mpLAM"], atol=1e-10)
    # in terms of the independent functions an eigenvector c becomes mix @ c
    coefficients = mix @ regressor._compute_psi(np.eye(len(ur))).T[:, order]
    overlap = np.abs(np.sum(coefficients.conj() * (ref["G"] @ ref["mpV"]), axis=0))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-9)
    # the operator takes PX @ mix @ c to PX @ mix @ k @ c = PX @ mpK @ mix @ c
    k = ur.conj() @ regressor.state_matrix_.T @ ur.T
    assert relative_error(mix @ k, ref["mpK"] @ mix) < 1e-10


def test_mpedmd_matches_gram_form(ref):
    regressor = MPEDMD().fit(ref["PX"], ref["PY"], sample_weight=weights(ref))

    assert relative_error(regressor.state_matrix_.T, ref["mpK_gram"]) < 1e-9
    order = matched(regressor.eigenvalues_, ref["mpLAM_gram"])
    np.testing.assert_allclose(
        regressor.eigenvalues_[order], ref["mpLAM_gram"], atol=1e-9
    )
    coefficients = regressor._compute_psi(np.eye(len(order))).T[:, order]
    overlap = np.abs(np.sum(coefficients.conj() * (ref["G"] @ ref["mpV_gram"]), axis=0))
    np.testing.assert_allclose(overlap, 1.0, atol=1e-8)


def test_truncated_reference_files_come_from_matlab_r2024b(truncated):
    _, want = truncated

    assert str(want["matlab_version"]).startswith("24.2")


def test_truncated_reference_keeps_fewer_directions_at_a_clear_gap(truncated):
    ref, want = truncated
    rank, basis, singular_values = int(want["rank"]), want["V"], want["S"]
    n_functions = ref["PX"].shape[1]

    assert rank < n_functions
    assert basis.shape == (n_functions, rank)
    # the gap keeps the retained directions from depending on rounding
    gap = singular_values[rank - 1] - singular_values[rank]
    assert gap > 1e-2 * singular_values[0]
    # the truncation is more than a change of basis: the operator differs
    assert relative_error(basis @ want["mpK"] @ basis.conj().T, ref["mpK"]) > 0.1


def test_truncated_reference_projects_onto_weighted_singular_vectors(truncated):
    ref, want = truncated
    rank, singular_values = int(want["rank"]), want["S"]
    sqrt_w = np.sqrt(np.broadcast_to(ref["W"], (ref["PX"].shape[0],)))[:, None]

    # MATLAB decomposed the stored inputs, with their weights
    np.testing.assert_allclose(
        np.linalg.svd(sqrt_w * ref["PX"], compute_uv=False),
        singular_values,
        rtol=1e-12,
    )
    # so the projected dictionary is orthogonal in the inner product of the data
    assert relative_error(want["G"], np.diag(singular_values[:rank] ** 2)) < 1e-12


@pytest.mark.parametrize("routine, tolerance, overlap", ROUTINES)
def test_truncated_mpedmd_matches_matlab_on_the_projected_dictionary(
    truncated, routine, tolerance, overlap
):
    ref, want = truncated
    regressor = MPEDMD(svd_rank=int(want["rank"]))
    regressor.fit(ref["PX"], ref["PY"], sample_weight=weights(ref))

    assert_truncated_agreement(regressor, ref["G"], want, routine, tolerance, overlap)


def test_lorenz_reference_has_the_size_of_the_reference_example(lorenz):
    ref = lorenz.ref

    assert (ref["n_delays"], ref["n_pairs"], ref["dt"]) == (500, 10**4, 0.1)
    assert len(ref["g"]) == 10**4 + 500
    assert lorenz.psi_x.shape == (10**4, 500)
    # the observable tanh((x y - 3 z) / 5) lies between -1 and 1
    assert np.abs(ref["g"]).max() <= 1
    assert str(ref["matlab_version"]).startswith("24.2")


def test_lorenz_mpedmd_matches_mpedmdqr(lorenz):
    ref, regressor = lorenz.ref, lorenz.regressor

    order = matched(regressor.eigenvalues_, ref["mpLAM"])
    np.testing.assert_allclose(regressor.eigenvalues_[order], ref["mpLAM"], atol=1e-10)
    # the matrix, through its action on the stored probe vectors
    k = regressor.state_matrix_.T
    assert relative_error(k @ ref["probe"], ref["mpK_probe"]) < 1e-10


def test_lorenz_spectral_measure_matches_matlab(lorenz):
    ref, regressor = lorenz.ref, lorenz.regressor
    order = matched(regressor.eigenvalues_, ref["mpLAM"])
    coefficients = regressor._compute_psi(np.eye(500)).T[:, order]

    # the observable is the first function of the delay dictionary
    measure = spectral_measure(coefficients, lorenz.gram, 0)

    mass = lorenz.gram[0, 0]
    np.testing.assert_allclose(measure, ref["MU"], atol=1e-9 * mass)
    np.testing.assert_allclose(measure.sum(), mass, rtol=1e-10)


def test_lorenz_mpedmd_matches_gram_form(lorenz):
    ref, regressor = lorenz.ref, lorenz.regressor

    order = matched(regressor.eigenvalues_, ref["mpLAM_gram"])
    np.testing.assert_allclose(
        regressor.eigenvalues_[order], ref["mpLAM_gram"], atol=1e-9
    )
    k = regressor.state_matrix_.T
    assert relative_error(k @ ref["probe"], ref["mpK_gram_probe"]) < 1e-9
    coefficients = regressor._compute_psi(np.eye(500)).T[:, order]
    measure = spectral_measure(coefficients, lorenz.gram, 0)
    np.testing.assert_allclose(measure, ref["MU_gram"], atol=1e-8 * lorenz.gram[0, 0])


def test_lorenz_time_delay_model_reproduces_matlab(lorenz):
    ref = lorenz.ref
    series = ref["g"][:, None]
    model = pk.Koopman(
        observables=pk.observables.TimeDelay(delay=1, n_delays=499),
        regressor=MPEDMD(),
    )
    model.fit(series)

    # TimeDelay orders the delays from the latest value to the earliest, the
    # reference from the earliest to the latest
    lifted = model.observables.transform(series)
    np.testing.assert_array_equal(lifted[:-1], lorenz.psi_x[:, ::-1])
    k = model.A.T[::-1, ::-1]
    assert relative_error(k @ ref["probe"], ref["mpK_probe"]) < 1e-10

    result = resdmd(model, series)
    order = matched(result.eigenvalues, ref["mpLAM"])
    np.testing.assert_allclose(result.eigenvalues[order], ref["mpLAM"], atol=1e-10)
    np.testing.assert_allclose(result.residuals[order], ref["R"], rtol=1e-9)
    # for the model the observable is the last function of the dictionary
    measure = spectral_measure(
        result.coefficients[:, order], lorenz.gram[::-1, ::-1], -1
    )
    np.testing.assert_allclose(measure, ref["MU"], atol=1e-9 * lorenz.gram[0, 0])


def test_lorenz_pseudospectrum_matches_koop_pseudo_spec_qr(lorenz):
    ref = lorenz.ref

    res = pseudospectrum(lorenz.psi_x, lorenz.psi_y, ref["z_pts"])

    # The matrices of the routine have a norm of about one here, and the
    # squared residuals lie between 1e-7 and 0.25.
    np.testing.assert_allclose(
        res**2, np.real(ref["RES_qr"] ** 2), rtol=1e-9, atol=1e-11
    )
    np.testing.assert_allclose(
        res**2, np.maximum(ref["RES_qr_dense_sq"], 0.0), rtol=1e-9, atol=1e-11
    )


def test_lorenz_truncated_reference_keeps_fewer_directions_at_a_clear_gap(
    lorenz, lorenz_truncated
):
    ref, (want, _) = lorenz.ref, lorenz_truncated
    rank, basis, singular_values = int(want["rank"]), want["V"], want["S"]

    assert rank == ref["rank"] < 500
    assert basis.shape == (500, rank)
    # MATLAB decomposed the delay dictionary of the stored series
    np.testing.assert_allclose(
        np.linalg.svd(lorenz.psi_x / 100, compute_uv=False),
        singular_values,
        rtol=1e-12,
    )
    assert relative_error(want["G"], np.diag(singular_values[:rank] ** 2)) < 1e-12
    # the singular values come in pairs; the rank lies at a gap between two
    gap = singular_values[rank - 1] - singular_values[rank]
    assert gap > 1e-2 * singular_values[0]
    # the truncation is more than a change of basis: the operator differs
    k = basis @ want["mpK"] @ basis.conj().T
    assert relative_error(k @ ref["probe"], ref["mpK_probe"]) > 0.1
    assert str(want["matlab_version"]).startswith("24.2")


@pytest.mark.parametrize("routine, tolerance, overlap", ROUTINES)
def test_lorenz_truncated_mpedmd_matches_matlab(
    lorenz, lorenz_truncated, routine, tolerance, overlap
):
    want, regressor = lorenz_truncated

    assert_truncated_agreement(
        regressor, lorenz.gram, want, routine, tolerance, overlap
    )


def test_eigenpair_residuals_match_official_inline_lines(duffing):
    res = eigenpair_residuals(
        duffing["PX"], duffing["PY"], duffing["LAM"], duffing["V"]
    )

    np.testing.assert_allclose(res, duffing["R"], rtol=1e-9, atol=1e-12)


def test_edmd_model_reproduces_matlab_eigenvalues_and_residuals(duffing):
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=4), regressor=EDMD()
    )
    model.fit(duffing["X"], duffing["Y"])
    lifted = model.observables.transform(duffing["X"])
    assert relative_error(lifted, duffing["PX"]) < 1e-13

    result = resdmd(model, duffing["X"], duffing["Y"])

    order = matched(result.eigenvalues, duffing["LAM"])
    np.testing.assert_allclose(result.eigenvalues[order], duffing["LAM"], atol=1e-10)
    # the pair of the constant function has a residual at rounding level
    np.testing.assert_allclose(
        result.residuals[order], duffing["R"], rtol=1e-9, atol=1e-12
    )


def test_mpedmd_model_reproduces_matlab_operator(duffing):
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=4), regressor=MPEDMD()
    )
    model.fit(duffing["X"], duffing["Y"])

    assert relative_error(model.A.T, duffing["mpK"]) < 1e-10


def test_truncated_mpedmd_model_reproduces_matlab_operator(duffing):
    want = load_truncated("duffing")
    model = pk.Koopman(
        observables=pk.observables.Polynomial(degree=4),
        regressor=MPEDMD(svd_rank=int(want["rank"])),
    )
    model.fit(duffing["X"], duffing["Y"])

    ur, basis = model.ur, want["V"]
    k = basis @ want["mpK"] @ basis.conj().T
    assert relative_error(ur.conj() @ model.A.T @ ur.T, k) < 1e-10
    # one step of the model is the MATLAB operator applied to the dictionary
    np.testing.assert_allclose(
        model.predict(duffing["X"]),
        model.observables.inverse(duffing["PX"] @ k),
        atol=1e-10,
    )
