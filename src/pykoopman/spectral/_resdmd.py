"""Residual dynamic mode decomposition (ResDMD).

The definitions and references are in the documentation of
:mod:`pykoopman.spectral`. The routines ``pseudospectrum`` and
``pseudospectrum_from_matrices`` are ports of ``KoopPseudoSpecQR.m`` and
``KoopPseudoSpec.m`` from https://github.com/MColbrook/spectralcomputations
(commit 8e7d5e469168, MIT license, copyright 2026 Matthew Colbrook; see
``LICENSE-THIRD-PARTY``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
from sklearn.utils.validation import check_is_fitted

from ..common._weighted import check_snapshot_pair
from ..common._weighted import weighted_qr
from ..koopman import Koopman
from ..koopman_continuous import KoopmanContinuous
from ..regression import EDMD
from ..regression import MPEDMD


def galerkin_matrices(psi_x, psi_y, weights=None):
    """Compute the three ResDMD matrices from dictionary values.

    Args:
        psi_x (array-like): Dictionary evaluated at the snapshots, with shape
            (n_pairs, n_functions).
        psi_y (array-like): Dictionary evaluated one time step later, with the
            same shape.
        weights (None, float or array-like, optional): Quadrature weights of
            the snapshot pairs, a scalar or an array of shape (n_pairs,).
            Defaults to ``1 / n_pairs`` for every pair.

    Returns:
        tuple: The matrices ``G = psi_x^H W psi_x``, ``A = psi_x^H W psi_y`` and
        ``L = psi_y^H W psi_y``, each of shape (n_functions, n_functions).
    """
    psi_x, psi_y, sqrt_w = check_snapshot_pair(psi_x, psi_y, weights)
    weighted_x = sqrt_w * psi_x
    weighted_y = sqrt_w * psi_y
    return (
        weighted_x.conj().T @ weighted_x,
        weighted_x.conj().T @ weighted_y,
        weighted_y.conj().T @ weighted_y,
    )


def eigenpair_residuals(psi_x, psi_y, eigenvalues, coefficients, weights=None):
    """Compute the ResDMD residual of candidate Koopman eigenpairs.

    The residual of the pair ``(lam, g)`` is

    ``||sqrt(W) (psi_y g - lam psi_x g)|| / ||sqrt(W) psi_x g||``,

    which equals the matrix formula in the documentation of
    :mod:`pykoopman.spectral` without its cancellation for small residuals. A
    residual close to zero means that the function ``psi g`` nearly satisfies
    the eigenvalue equation on the data, while a spurious eigenpair of a
    finite matrix has a large residual.

    Args:
        psi_x (array-like): Dictionary evaluated at the snapshots, with shape
            (n_pairs, n_functions).
        psi_y (array-like): Dictionary evaluated one time step later, with the
            same shape.
        eigenvalues (array-like): Candidate eigenvalues, with shape (k,).
        coefficients (array-like): Coefficients of the candidate eigenfunctions
            in the dictionary, one column per eigenvalue, with shape
            (n_functions, k). A single pair may be given as a scalar and a
            vector of shape (n_functions,).
        weights (None, float or array-like, optional): Quadrature weights of
            the snapshot pairs. Defaults to ``1 / n_pairs`` for every pair.

    Returns:
        numpy.ndarray: The residuals, with shape (k,).

    Raises:
        ValueError: If the shapes disagree or a candidate function vanishes at
            all snapshots.
    """
    psi_x, psi_y, sqrt_w = check_snapshot_pair(psi_x, psi_y, weights)
    n_functions = psi_x.shape[1]
    eigenvalues = np.atleast_1d(np.asarray(eigenvalues))
    coefficients = np.asarray(coefficients)
    if coefficients.ndim == 1:
        coefficients = coefficients[:, None]
    if coefficients.ndim != 2 or coefficients.shape[0] != n_functions:
        raise ValueError(
            f"coefficients must have shape ({n_functions}, k) or "
            f"({n_functions},), one row per dictionary function; got shape "
            f"{coefficients.shape}."
        )
    if eigenvalues.ndim != 1 or eigenvalues.size != coefficients.shape[1]:
        raise ValueError(
            "eigenvalues must hold one value per column of coefficients; got "
            f"{eigenvalues.size} eigenvalues and {coefficients.shape[1]} "
            "coefficient vectors."
        )
    function_x = sqrt_w * (psi_x @ coefficients)
    function_y = sqrt_w * (psi_y @ coefficients)
    norms = np.linalg.norm(function_x, axis=0)
    if np.any(norms == 0):
        raise ValueError(
            "A coefficient vector defines a function that vanishes on the data, "
            "so its residual is undefined."
        )
    return np.linalg.norm(function_y - function_x * eigenvalues, axis=0) / norms


def pseudospectrum(psi_x, psi_y, z, weights=None, return_eigenfunctions=False):
    """Compute the smallest ResDMD residual at points of the complex plane.

    For every point ``z`` this is the minimum of the residual of ``(z, g)``
    over all coefficient vectors ``g``. The set of points where the result is
    below ``epsilon`` approximates the ``epsilon``-pseudospectrum of the
    Koopman operator, and a local minimum close to zero marks a part of the
    spectrum that the dictionary resolves.

    This is a port of ``KoopPseudoSpecQR``: with the economy QR factorization
    ``sqrt(W) psi_x = Q R`` and ``C = sqrt(W) psi_y R^{-1}``, the squared
    residual is the smallest eigenvalue of
    ``C^H C - z (Q^H C)^H - conj(z) Q^H C + |z|^2 I``. A dense Hermitian
    eigensolver replaces ``eigs``, and a smallest eigenvalue that rounding
    makes negative gives the residual zero. Because the residual is the square
    root of an eigenvalue, it is resolved only down to about
    ``1e-8 * (c + |z|)``, where ``c`` is the norm of ``C``; smaller residuals
    may be returned as zero. This floor does not depend on the scale of the
    data.

    Args:
        psi_x (array-like): Dictionary evaluated at the snapshots, with shape
            (n_pairs, n_functions).
        psi_y (array-like): Dictionary evaluated one time step later, with the
            same shape.
        z (array-like): Points of the complex plane, of any shape.
        weights (None, float or array-like, optional): Quadrature weights of
            the snapshot pairs. Defaults to ``1 / n_pairs`` for every pair.
        return_eigenfunctions (bool, optional): If True, also return the
            coefficients of the minimizing functions. Defaults to False.

    Returns:
        numpy.ndarray or tuple: The residuals, with the shape of ``z``. If
        ``return_eigenfunctions`` is True, a tuple of the residuals and an
        array of shape (n_functions, z.size) whose column ``j`` holds the
        coefficients of the pseudoeigenfunction for ``z.ravel()[j]``,
        normalized to unit weighted norm on the data.

    Raises:
        ValueError: If the dictionary is rank deficient on the data.
    """
    psi_x, psi_y, sqrt_w = check_snapshot_pair(psi_x, psi_y, weights)
    q, r = weighted_qr(psi_x, sqrt_w)
    # C = sqrt(W) psi_y R^{-1}, from the triangular system R^T C^T = (...)^T
    c = scipy.linalg.solve_triangular(r, (sqrt_w * psi_y).T, trans="T").T
    residuals, vectors = _minimal_residuals(
        c.conj().T @ c, q.conj().T @ c, np.eye(r.shape[0]), z, return_eigenfunctions
    )
    if return_eigenfunctions:
        return residuals, scipy.linalg.solve_triangular(r, vectors)
    return residuals


def pseudospectrum_from_matrices(
    G, A, L, z, reg_param=1e-14, return_eigenfunctions=False
):
    """Compute the smallest ResDMD residual from the matrices G, A and L.

    This is a port of ``KoopPseudoSpec``, for cases in which only the matrices
    are available. In exact arithmetic it gives the same quantity as
    :func:`pseudospectrum`. In floating point it is less accurate, because it
    works with the Gram matrix, whose condition number is the square of that
    of the dictionary on the data: the error of the squared residual grows
    like the condition number of ``G`` times the machine precision. Prefer
    :func:`pseudospectrum` whenever the data are available.

    The matrices are first rescaled so that ``G`` has a unit diagonal, which
    makes the result independent of how the dictionary functions are scaled.
    As in the reference, ``G`` is then regularized by ``reg_param`` times its
    2-norm before its inverse square root is formed.

    Args:
        G (array-like): Gram matrix ``psi_x^H W psi_x``, with shape
            (n_functions, n_functions).
        A (array-like): Matrix ``psi_x^H W psi_y``, with the same shape.
        L (array-like): Matrix ``psi_y^H W psi_y``, with the same shape.
        z (array-like): Points of the complex plane, of any shape.
        reg_param (float, optional): Relative regularization of ``G``. Defaults
            to 1e-14.
        return_eigenfunctions (bool, optional): If True, also return the
            coefficients of the minimizing functions. Defaults to False.

    Returns:
        numpy.ndarray or tuple: As for :func:`pseudospectrum`.

    Raises:
        ValueError: If the matrices are not square, differ in shape or are not
            finite, or if ``G`` is not positive definite or is numerically
            singular. The latter happens for a dictionary with linearly
            dependent functions and for one that is too ill conditioned for
            the matrix form.
    """
    g_mat = np.asarray(G)
    a_mat = np.asarray(A)
    l_mat = np.asarray(L)
    shapes = {g_mat.shape, a_mat.shape, l_mat.shape}
    if g_mat.ndim != 2 or g_mat.shape[0] != g_mat.shape[1] or len(shapes) != 1:
        raise ValueError(
            "G, A and L must be square matrices of the same size; got shapes "
            f"{g_mat.shape}, {a_mat.shape} and {l_mat.shape}."
        )
    if not all(np.isfinite(matrix).all() for matrix in (g_mat, a_mat, l_mat)):
        raise ValueError("G, A and L must contain only finite values.")
    g_mat = (g_mat + g_mat.conj().T) / 2
    l_mat = (l_mat + l_mat.conj().T) / 2
    diagonal = np.real(np.diag(g_mat))
    if np.any(diagonal <= 0):
        raise ValueError(
            "G must be positive definite, but its diagonal has entries that are "
            "not positive."
        )
    # Give every dictionary function unit norm. The residual does not depend
    # on this scaling, but the regularization and the rounding errors do.
    scaling = 1.0 / np.sqrt(diagonal)
    g_mat = scaling[:, None] * g_mat * scaling
    a_mat = scaling[:, None] * a_mat * scaling
    l_mat = scaling[:, None] * l_mat * scaling
    n_functions = g_mat.shape[0]
    values = scipy.linalg.eigvalsh(g_mat)
    if values[0] <= n_functions * np.finfo(float).eps * values[-1]:
        raise ValueError(
            "G is numerically singular or not positive definite: after scaling "
            f"to a unit diagonal its eigenvalues range from {values[0]:.3g} to "
            f"{values[-1]:.3g}. The dictionary has linearly dependent functions "
            "on the data or is too ill conditioned for the matrix form. Remove "
            "dependent functions, or use pseudospectrum on the data."
        )
    # the largest eigenvalue is the 2-norm of the Hermitian matrix G
    regularized = g_mat + values[-1] * reg_param * np.eye(n_functions)
    values, basis = scipy.linalg.eigh(regularized)
    inv_sqrt_g = (basis / np.sqrt(values)) @ basis.conj().T
    residuals, vectors = _minimal_residuals(
        inv_sqrt_g @ l_mat @ inv_sqrt_g,
        inv_sqrt_g @ a_mat @ inv_sqrt_g,
        inv_sqrt_g @ g_mat @ inv_sqrt_g,
        z,
        return_eigenfunctions,
    )
    if return_eigenfunctions:
        return residuals, scaling[:, None] * (inv_sqrt_g @ vectors)
    return residuals


@dataclass(frozen=True, eq=False)
class ResDMDResult:
    """Residuals of the Koopman eigenpairs of a fitted model.

    Attributes:
        eigenvalues (numpy.ndarray): Discrete-time Koopman eigenvalues of the
            model, with shape (n_eigenpairs,).
        residuals (numpy.ndarray): ResDMD residual of each eigenpair, with
            shape (n_eigenpairs,). A small residual means that the eigenpair
            nearly satisfies the eigenvalue equation on the data; a large one
            marks a spurious eigenpair.
        coefficients (numpy.ndarray): Coefficients of the eigenfunctions in
            the dictionary of the model, with shape
            (n_functions, n_eigenpairs). Column ``j`` belongs to
            ``eigenvalues[j]``, and ``observables.transform(x) @ coefficients``
            evaluates the eigenfunctions at the states ``x``.
    """

    eigenvalues: np.ndarray
    residuals: np.ndarray
    coefficients: np.ndarray

    def mask(self, threshold):
        """Mark the eigenpairs whose residual is at most ``threshold``.

        Args:
            threshold (float): Largest residual to accept.

        Returns:
            numpy.ndarray: Boolean array of shape (n_eigenpairs,).
        """
        return self.residuals <= threshold


def resdmd(model, x, y=None, weights=None):
    """Compute the ResDMD residuals of the eigenpairs of a fitted model.

    The eigenvalues and eigenfunctions are those of the model. The data on
    which the residuals are evaluated may be the data the model was fitted to
    or other snapshots of the same system.

    Args:
        model (pykoopman.Koopman): A fitted discrete-time model whose regressor
            is :class:`pykoopman.regression.EDMD` or
            :class:`pykoopman.regression.MPEDMD`.
        x (numpy.ndarray): States, with shape (n_samples, n_input_features).
        y (numpy.ndarray, optional): States one time step after ``x``, with
            the same shape. If None, ``x`` is taken as a single trajectory, and
            consecutive rows of the lifted trajectory form the snapshot pairs.
            Defaults to None.
        weights (None, float or numpy.ndarray, optional): Quadrature weights,
            a positive scalar or one positive entry per snapshot pair. The
            number of pairs is the number of rows that the observables return
            for ``x``, minus one if ``y`` is None. Defaults to None, which
            weights all pairs equally.

    Returns:
        ResDMDResult: The eigenvalues, their residuals and the coefficients of
        the eigenfunctions.

    Raises:
        TypeError: If ``model`` is not a Koopman model.
        NotImplementedError: If the model is a continuous-time model or uses
            another regressor. For such models, evaluate a dictionary on the
            data and call :func:`eigenpair_residuals` or :func:`pseudospectrum`.
        ValueError: If the data are not 2-D arrays of matching shape. A list of
            trajectories is not supported; pass snapshot pairs instead.
    """
    if not isinstance(model, Koopman):
        raise TypeError(
            "model must be a fitted pykoopman.Koopman instance; got "
            f"{type(model).__name__}."
        )
    if isinstance(model, KoopmanContinuous):
        raise NotImplementedError(
            "resdmd supports discrete-time Koopman models only; got a "
            "KoopmanContinuous model."
        )
    check_is_fitted(model, "_pipeline")
    regressor = model._pipeline.steps[-1][1]
    if not isinstance(regressor, (EDMD, MPEDMD)):
        raise NotImplementedError(
            "resdmd supports models fitted with the EDMD or MPEDMD regressor; "
            f"got {type(regressor).__name__}. For other models, evaluate a "
            "dictionary on the data and use eigenpair_residuals or "
            "pseudospectrum."
        )
    psi_x, psi_y = _lifted_pairs(model, x, y)
    # Row j of _compute_psi(identity) holds the coefficients of eigenfunction j
    # in the dictionary, whatever convention the regressor stores them in.
    coefficients = regressor._compute_psi(np.eye(psi_x.shape[1])).T
    eigenvalues = model.lamda_array
    residuals = eigenpair_residuals(psi_x, psi_y, eigenvalues, coefficients, weights)
    return ResDMDResult(
        eigenvalues=eigenvalues, residuals=residuals, coefficients=coefficients
    )


def _lifted_pairs(model, x, y):
    """Evaluate the dictionary of ``model`` at the snapshot pairs."""
    x = _as_states(x, "x")
    lifted_x = model.observables.transform(x)
    if y is None:
        return lifted_x[:-1], lifted_x[1:]
    y = _as_states(y, "y")
    if x.shape != y.shape:
        raise ValueError(
            f"x and y must have the same shape; got {x.shape} and {y.shape}."
        )
    return lifted_x, model.observables.transform(y)


def _as_states(states, name):
    """Convert states to a 2-D array, rejecting lists of trajectories."""
    try:
        states = np.asarray(states)
    except ValueError:
        states = None
    if states is None or states.ndim != 2 or states.dtype.kind not in "fciub":
        raise ValueError(
            f"{name} must be a 2-D array of shape (n_samples, n_input_features). "
            "A list of trajectories is not supported; pass snapshot pairs x and "
            "y instead."
        )
    return states


def _minimal_residuals(l_mat, a_mat, g_mat, z, return_eigenfunctions):
    """Smallest eigenpair of ``L - z A^H - conj(z) A + |z|^2 G`` for every z.

    Returns the square roots of the smallest eigenvalues with the shape of
    ``z`` and, if requested, the eigenvectors as columns (else None).
    """
    points = np.asarray(z, dtype=complex)
    flat = points.ravel()
    a_adjoint = a_mat.conj().T
    residuals = np.empty(flat.size)
    vectors = None
    if return_eigenfunctions:
        vectors = np.empty((l_mat.shape[0], flat.size), dtype=complex)
    for j, point in enumerate(flat):
        shifted = (
            l_mat - point * a_adjoint - np.conj(point) * a_mat + abs(point) ** 2 * g_mat
        )
        shifted = (shifted + shifted.conj().T) / 2
        if return_eigenfunctions:
            value, vector = scipy.linalg.eigh(shifted, subset_by_index=[0, 0])
            vectors[:, j] = vector[:, 0]
        else:
            value = scipy.linalg.eigh(
                shifted, eigvals_only=True, subset_by_index=[0, 0]
            )
        residuals[j] = np.sqrt(max(value[0], 0.0))
    return residuals.reshape(points.shape), vectors
