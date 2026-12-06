"""Residual dynamic mode decomposition (ResDMD).

ResDMD measures how well a candidate eigenpair of the Koopman operator
satisfies the eigenvalue equation on snapshot data. For a dictionary
:math:`\\psi_1, \\dots, \\psi_N`, snapshot pairs :math:`(x_m, y_m = F(x_m))`
and quadrature weights :math:`w_m`, let :math:`\\Psi_X` and :math:`\\Psi_Y`
hold the dictionary evaluated at the :math:`x_m` and the :math:`y_m`, one row
per pair, and :math:`W = \\mathrm{diag}(w)`. With

.. math::
    G = \\Psi_X^* W \\Psi_X, \\quad A = \\Psi_X^* W \\Psi_Y, \\quad
    L = \\Psi_Y^* W \\Psi_Y,

the residual of a pair :math:`(\\lambda, g)` is

.. math::
    \\mathrm{res}(\\lambda, g)^2 = \\frac{g^* (L - \\lambda A^* -
    \\bar{\\lambda} A + |\\lambda|^2 G) g}{g^* G g},

the quadrature approximation of :math:`\\|(\\mathcal{K} - \\lambda)
\\psi_g\\| / \\|\\psi_g\\|` for :math:`\\psi_g = \\sum_j g_j \\psi_j`.

The numerical routines are ports of ``KoopPseudoSpecQR.m`` and
``KoopPseudoSpec.m`` from https://github.com/MColbrook/spectralcomputations
(commit 8e7d5e469168, MIT license, copyright 2026 Matthew Colbrook; see
``LICENSE-THIRD-PARTY``).

References:
    `M.J. Colbrook, A. Townsend
    "Rigorous data-driven computation of spectral properties of Koopman
    operators for dynamical systems."
    Communications on Pure and Applied Mathematics, 77(1), 221-283, 2024.
    <https://doi.org/10.1002/cpa.22125>`_

    `M.J. Colbrook, L.J. Ayton, M. Szőke
    "Residual dynamic mode decomposition: robust and verified Koopmanism."
    Journal of Fluid Mechanics, 955, A21, 2023.
    <https://doi.org/10.1017/jfm.2022.1052>`_
"""
from __future__ import annotations

import numpy as np
import scipy.linalg

from ..common._weighted import check_snapshot_pair
from ..common._weighted import weighted_qr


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

    which equals the matrix formula in the module docstring without its
    cancellation for small residuals. A residual close to zero means that the
    function ``psi g`` nearly satisfies the eigenvalue equation on the data,
    while a spurious eigenpair of a finite matrix has a large residual.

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
    root of an eigenvalue, values below about ``1e-8`` times the scale of the
    data are not resolved.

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

    This is a port of ``KoopPseudoSpec``. It gives the same quantity as
    :func:`pseudospectrum` and is meant for cases in which only the matrices
    are available. ``G`` is regularized by ``reg_param`` times its 2-norm before
    its inverse square root is formed.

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
        ValueError: If the matrices are not square or differ in shape.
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
    g_mat = (g_mat + g_mat.conj().T) / 2
    l_mat = (l_mat + l_mat.conj().T) / 2
    regularized = g_mat + np.linalg.norm(g_mat, 2) * reg_param * np.eye(g_mat.shape[0])
    values, basis = scipy.linalg.eigh(regularized)
    scale = np.zeros_like(values)
    nonzero = np.abs(values) > 0
    scale[nonzero] = 1.0 / np.sqrt(np.abs(values[nonzero]))
    inv_sqrt_g = (basis * scale) @ basis.conj().T
    residuals, vectors = _minimal_residuals(
        inv_sqrt_g @ l_mat @ inv_sqrt_g,
        inv_sqrt_g @ a_mat @ inv_sqrt_g,
        inv_sqrt_g @ g_mat @ inv_sqrt_g,
        z,
        return_eigenfunctions,
    )
    if return_eigenfunctions:
        return residuals, inv_sqrt_g @ vectors
    return residuals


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
