"""Comparison with the MATLAB reference code of M. J. Colbrook.

The files ``colbrook/reference_*.mat`` hold inputs together with the output
that the official MATLAB routines gave for them; ``colbrook/README.md`` says
how they were produced. The tests feed the stored inputs to pykoopman and
compare with the stored MATLAB output, so they need no MATLAB.
"""
from __future__ import annotations

import pathlib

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
