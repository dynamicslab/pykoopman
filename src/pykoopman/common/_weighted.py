"""Private helpers for snapshot data with quadrature weights."""
from __future__ import annotations

import numpy as np
import scipy.linalg


def check_snapshot_pair(psi_x, psi_y, weights=None):
    """Validate dictionary values at snapshot pairs and their quadrature weights.

    Args:
        psi_x (array-like): Dictionary evaluated at the snapshots, with shape
            (n_pairs, n_functions).
        psi_y (array-like): Dictionary evaluated one time step later, with the
            same shape.
        weights (None, float or array-like): Quadrature weights. ``None`` gives
            every pair the weight ``1 / n_pairs``, a scalar is used for every
            pair, and an array must have shape (n_pairs,). Weights must be
            positive and finite.

    Returns:
        tuple: ``psi_x`` and ``psi_y`` as float or complex arrays, and the
        square roots of the weights with shape (n_pairs, 1).

    Raises:
        ValueError: If the shapes disagree, the data are not finite numbers or
            the weights are invalid.
    """
    psi_x = np.asarray(psi_x)
    psi_y = np.asarray(psi_y)
    if psi_x.ndim != 2 or psi_y.ndim != 2:
        raise ValueError(
            "psi_x and psi_y must be 2-D arrays of shape (n_pairs, n_functions); "
            f"got {psi_x.ndim}-D and {psi_y.ndim}-D arrays."
        )
    if psi_x.shape != psi_y.shape:
        raise ValueError(
            "psi_x and psi_y must have the same shape; "
            f"got {psi_x.shape} and {psi_y.shape}."
        )
    n_pairs, n_functions = psi_x.shape
    if n_pairs == 0 or n_functions == 0:
        raise ValueError(
            "psi_x and psi_y must hold at least one snapshot pair and one "
            f"dictionary function; got shape {psi_x.shape}."
        )
    try:
        dtype = np.result_type(psi_x.dtype, psi_y.dtype, np.float64)
    except TypeError:
        dtype = np.dtype(object)
    if dtype.kind not in "fc":
        raise ValueError("psi_x and psi_y must contain real or complex numbers.")
    psi_x = psi_x.astype(dtype, copy=False)
    psi_y = psi_y.astype(dtype, copy=False)
    if not (np.isfinite(psi_x).all() and np.isfinite(psi_y).all()):
        raise ValueError("psi_x and psi_y must contain only finite values.")
    return psi_x, psi_y, _sqrt_weights(weights, n_pairs)


def _sqrt_weights(weights, n_pairs):
    """Return the square roots of the quadrature weights as a column."""
    if weights is None:
        return np.full((n_pairs, 1), 1.0 / np.sqrt(n_pairs))
    try:
        weights = np.asarray(weights, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("weights must be real numbers.") from error
    if weights.ndim == 0:
        weights = np.full(n_pairs, float(weights))
    elif weights.shape != (n_pairs,):
        raise ValueError(
            f"weights must be a scalar or have shape ({n_pairs},), one weight "
            f"per snapshot pair; got shape {weights.shape}."
        )
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("weights must be positive and finite.")
    return np.sqrt(weights)[:, None]


def weighted_qr(psi_x, sqrt_w):
    """Economy QR factorization of ``sqrt(W) psi_x`` with a rank check.

    Args:
        psi_x (numpy.ndarray): Dictionary evaluated at the snapshots, with shape
            (n_pairs, n_functions).
        sqrt_w (numpy.ndarray): Square roots of the quadrature weights, with
            shape (n_pairs, 1).

    Returns:
        tuple: ``q`` with orthonormal columns, shape (n_pairs, n_functions), and
        the upper triangular ``r``, shape (n_functions, n_functions), such that
        ``sqrt_w * psi_x == q @ r``.

    Raises:
        ValueError: If there are fewer pairs than functions or the dictionary
            is numerically rank deficient on the data.
    """
    n_pairs, n_functions = psi_x.shape
    if n_pairs < n_functions:
        raise ValueError(
            "The data must contain at least as many snapshot pairs as the "
            f"dictionary has functions; got {n_pairs} pairs and {n_functions} "
            "functions."
        )
    q, r = scipy.linalg.qr(sqrt_w * psi_x, mode="economic")
    # The rank is judged on columns of unit norm, because the algorithms that
    # use this factorization do not depend on how the functions are scaled.
    rank = unit_column_rank(r, max(n_pairs, n_functions))
    if rank < n_functions:
        raise ValueError(
            f"The dictionary has rank {rank} on the data but {n_functions} "
            "functions. Remove linearly dependent functions or add data."
        )
    return q, r


def unit_column_rank(matrix, size=None):
    """Numerical rank of a matrix after its columns are scaled to unit norm.

    Args:
        matrix (numpy.ndarray): A 2-D array.
        size (int, optional): Factor of the machine precision in the relative
            threshold for a vanishing singular value. Defaults to the larger
            dimension of ``matrix``. For the triangular factor of a larger
            matrix, pass the larger dimension of that matrix.

    Returns:
        int: Number of singular values of the scaled matrix above the
        threshold. Columns of zero norm do not count.
    """
    if size is None:
        size = max(matrix.shape)
    norms = np.linalg.norm(matrix, axis=0)
    nonzero = norms > 0
    if not nonzero.any():
        return 0
    singular_values = scipy.linalg.svdvals(matrix[:, nonzero] / norms[nonzero])
    tolerance = singular_values[0] * size * np.finfo(float).eps
    return int(np.count_nonzero(singular_values > tolerance))
