"""module for measure-preserving extended dmd"""
from __future__ import annotations

import numbers
import warnings

import numpy as np
import scipy.linalg
from pydmd.utils import compute_svd
from sklearn.utils.validation import check_is_fitted

from ..common._weighted import check_snapshot_pair
from ..common._weighted import unit_column_rank
from ..common._weighted import weighted_qr
from ._base import BaseRegressor

# With svd_rank, fit warns if rounding errors exceed this share of a retained
# direction.
_REPORTED_ROUNDING_SHARE = 1e-6


class MPEDMD(BaseRegressor):
    """Measure-preserving extended DMD (mpEDMD) regressor.

    For a dynamical system that preserves a measure, the Koopman operator is an
    isometry, while the matrix that EDMD computes from a finite dictionary is
    in general not. mpEDMD replaces the EDMD matrix by the closest matrix that
    is unitary in the inner product defined by the data, which amounts to an
    orthogonal Procrustes problem. All eigenvalues then lie on the unit circle,
    and the eigenfunctions are orthonormal with respect to the data.

    With the dictionary evaluated at the snapshot pairs in the rows of
    :math:`\\Psi_X` and :math:`\\Psi_Y`, quadrature weights
    :math:`W = \\mathrm{diag}(w)` and the economy QR factorization
    :math:`W^{1/2} \\Psi_X = Q R`, the algorithm computes the singular value
    decomposition :math:`R^{-*} \\Psi_Y^* W^{1/2} Q = U \\Sigma V^*` and sets

    .. math::
        K = R^{-1} V U^* R,

    so that :math:`\\Psi_X K \\approx \\Psi_Y`. Following the convention of
    this package, ``state_matrix_`` is the transpose of :math:`K`, which acts on
    column vectors of observables.

    The method is intended for measure-preserving dynamics, for example
    Hamiltonian systems or dynamics on an attractor sampled along a long
    trajectory. On dissipative data it still returns a unitary matrix, which
    then does not describe the decay.

    By default the dictionary must be linearly independent on the data, as for
    the reference routine. Data on a lower-dimensional set, for example a
    single periodic orbit, make a polynomial dictionary dependent, and ``fit``
    then raises an error.

    With ``svd_rank`` the dictionary is first projected onto leading singular
    directions of the weighted data :math:`W^{1/2} \\Psi_X`, and the algorithm
    above is applied to the projected dictionary. ``svd_rank=-1`` keeps all
    directions that the data resolve, which removes the dependence. The
    attribute ``ur`` then holds an orthonormal basis of the retained
    directions, ``state_matrix_`` acts on the coordinates
    :math:`\\mathrm{ur}^* \\psi(x)`, and ``predict`` returns
    ``x @ conj(ur) @ state_matrix_.T @ ur.T``, all as for :class:`EDMD`. The
    data may then also contain fewer snapshot pairs than dictionary functions,
    as in a proper orthogonal decomposition of a high-dimensional state. The
    script ``mpEDMD_turbulent_flow.m`` of
    https://github.com/MColbrook/Measure-preserving-Extended-Dynamic-Mode-Decomposition
    prepares its dictionary in this way.

    Unlike the algorithm without ``svd_rank``, the projection depends on how
    the dictionary functions are scaled, because the singular value
    decomposition weighs every function by its size on the data. Rounding
    errors are about the machine precision times the largest singular value.
    They are a correspondingly larger share of a direction with a small
    singular value and of a dictionary function that is small on the data. A
    function that is smaller than the largest ones by a factor of about
    ``1 / (max(M, N) * eps)`` is lost, even if it is independent of the
    others. ``fit`` warns when functions are lost in this way, and when
    rounding errors exceed a share of 1e-6 of a retained direction. It does
    not warn about small functions as such, because small components are
    ordinary in a field on a grid. In a dictionary whose small functions
    matter this needs care: for ``Polynomial(4)`` on a circle of radius 1e5
    the monomials range from 1 to 1e20, all nine directions are found, and
    the predicted state is still wrong by 16 percent. Scaling the state, or
    the dictionary functions, to a similar size avoids all of this. If
    singular values at the truncation boundary are equal or nearly equal, the
    retained directions, and with them the predictions, depend on rounding.

    The eigenvalues in ``eigenvalues_`` come from the unitary factor. Without
    ``svd_rank`` they are accurate to about the machine precision times the
    condition number of the dictionary on the data, taken after the functions
    are scaled to unit norm. With ``svd_rank`` the ratio of the largest to the
    smallest retained singular value takes the place of the condition number.
    Eigenvalues that are recomputed from ``state_matrix_`` lose accuracy with
    the square of that number.

    This is a port of ``mpEDMDqr.m`` from
    https://github.com/MColbrook/spectralcomputations (commit 8e7d5e469168, MIT
    license, copyright 2026 Matthew Colbrook; see ``LICENSE-THIRD-PARTY``).

    See the following reference for more details:
        `M.J. Colbrook
        "The mpEDMD algorithm for data-driven computations of measure-preserving
        dynamical systems."
        SIAM Journal on Numerical Analysis, 61(3), 1585-1608, 2023.
        <https://doi.org/10.1137/22M1521407>`_

    Attributes:
        _coef_ (numpy.ndarray): The matrix ``state_matrix_``.
        _state_matrix_ (numpy.ndarray): Transpose of the mpEDMD matrix, with
            shape (r, r). Without ``svd_rank``, r is ``n_input_features_``; with
            it, r is the number of retained directions.
        _eigenvalues_ (numpy.ndarray): Eigenvalues of the mpEDMD matrix. They
            have modulus one.
        _eigenvectors_ (numpy.ndarray): Eigenvectors of ``state_matrix_``.
        _ur (numpy.ndarray): Orthonormal basis of the retained directions,
            with shape (n_input_features, r). The identity without
            ``svd_rank``.
        _unnormalized_modes (numpy.ndarray): ``ur`` times the eigenvectors.
        n_samples_ (int): Number of rows of the data passed to ``fit``.
        n_input_features_ (int): Number of dictionary functions.
    """

    def __init__(self, svd_rank=None):
        """Initialize the mpEDMD regressor.

        Args:
            svd_rank (None, int or float, optional): Truncation of the
                dictionary before mpEDMD is applied. ``None`` applies no
                truncation and requires a dictionary that is linearly
                independent on the data. Any other value projects the
                dictionary onto leading singular directions of the weighted
                data, which pydmd's ``compute_svd`` selects as it does for
                :class:`EDMD`: a positive integer keeps at most that many
                directions, a float between 0 and 1 keeps the smallest number
                of directions whose squared singular values reach this share
                of their sum, ``0`` applies the optimal hard threshold of
                Gavish and Donoho, and ``-1`` or ``1.0`` keep all directions.
                The integer ``1`` keeps one direction, while the float ``1.0``
                keeps all. A numpy integer is a number of directions here,
                while :class:`EDMD` reads it as "all directions". The hard
                threshold is meant for noisy data and can remove directions
                of data without noise. Directions whose singular value is
                zero up to rounding, relative to the largest one, are never
                kept, so that ``-1`` keeps the directions that the weighted
                data resolve numerically. Defaults to None.
        """
        self.svd_rank = svd_rank

    def fit(self, x, y=None, dt=None, sample_weight=None):
        """Fit the mpEDMD regressor to the given data.

        Args:
            x (numpy.ndarray): Dictionary evaluated at the snapshots, with shape
                (n_samples, n_features).
            y (numpy.ndarray, optional): Dictionary evaluated one time step
                later, with the same shape as ``x``. If None, ``x`` is taken as
                a single trajectory and consecutive rows form the snapshot
                pairs. Defaults to None.
            dt (scalar, optional): Discrete time-step. It is not used. Defaults
                to None.
            sample_weight (None, float or numpy.ndarray, optional): Quadrature
                weights of the snapshot pairs, a positive scalar or an array
                with one positive entry per pair. A trajectory of
                ``n_samples`` rows has ``n_samples - 1`` pairs. Defaults to
                None, which weights all pairs equally.

        Returns:
            self: Fitted MPEDMD instance.

        Raises:
            ValueError: If ``svd_rank``, the data or the weights are invalid.
                Without ``svd_rank`` also if the dictionary is rank deficient
                on the data, or if the data contain fewer snapshot pairs than
                there are dictionary functions.

        Warns:
            UserWarning: With ``svd_rank``, in three situations. It is an
                integer above the numerical rank of the dictionary on the
                data, and the numerical rank is used. Independent dictionary
                functions are lost because they are much smaller than others.
                Rounding errors exceed a share of 1e-6 of a retained
                direction.
        """
        svd_rank = _check_svd_rank(self.svd_rank)
        x = np.asarray(x)
        if x.ndim != 2:
            raise ValueError(
                "x must be a 2-D array of shape (n_samples, n_features); got a "
                f"{x.ndim}-D array."
            )
        if y is None:
            psi_x, psi_y = x[:-1], x[1:]
        else:
            psi_x, psi_y = x, y
        psi_x, psi_y, sqrt_w = check_snapshot_pair(psi_x, psi_y, sample_weight)

        if svd_rank is None:
            ur = None
            try:
                q, r = weighted_qr(psi_x, sqrt_w)
            except ValueError as error:
                raise ValueError(
                    f"{error} Alternatively, pass svd_rank to MPEDMD, for example "
                    "svd_rank=-1, which projects the dictionary onto the "
                    "directions that the data resolve. That projection depends "
                    "on the size of the dictionary functions, unlike the "
                    "algorithm without svd_rank. The documentation of MPEDMD "
                    "has notes on scaling."
                ) from None
        else:
            ur = _leading_directions(psi_x, sqrt_w, svd_rank)
            # From here on psi_x and psi_y hold the reduced dictionary, which
            # is the dictionary times conj(ur).
            psi_x, psi_y = psi_x @ ur.conj(), psi_y @ ur.conj()
            q, r = weighted_qr(psi_x, sqrt_w)
        # T = R^{-H} psi_y^H sqrt(W) Q, from the triangular system R^H T = (...)
        t = scipy.linalg.solve_triangular(r, (sqrt_w * psi_y).conj().T @ q, trans="C")
        u, _, vh = scipy.linalg.svd(t)
        polar_factor = vh.conj().T @ u.conj().T
        # The complex Schur form of a unitary matrix is diagonal, and its
        # Schur vectors are an orthonormal basis of eigenvectors.
        schur_form, schur_vectors = scipy.linalg.schur(polar_factor, output="complex")

        # K = R^{-1} V U^H R acts on rows; its transpose acts on columns
        state_matrix = scipy.linalg.solve_triangular(r, polar_factor @ r).T
        eigenvectors = r.T @ schur_vectors.conj()
        # Row j holds the coefficients of eigenfunction j in the dictionary
        # that entered the factorization. This is the inverse of the
        # eigenvector matrix, computed without inverting it.
        coefficients = scipy.linalg.solve_triangular(r, schur_vectors).T

        # The fitted state is stored only now, so that a fit that fails leaves
        # the state of an earlier fit as it was.
        self.n_samples_, self.n_input_features_ = x.shape
        self._state_matrix_ = state_matrix
        self._coef_ = state_matrix
        self._eigenvalues_ = np.diag(schur_form).copy()
        self._eigenvectors_ = eigenvectors
        self._truncated = ur is not None
        if self._truncated:
            self._ur = ur
            self._unnormalized_modes = ur @ eigenvectors
            self._tmp_compute_psi = coefficients @ ur.conj().T
        else:
            self._ur = np.eye(self.n_input_features_)
            self._unnormalized_modes = eigenvectors
            self._tmp_compute_psi = coefficients

        return self

    def predict(self, x):
        """Predict the next timestep based on the given data.

        Args:
            x (numpy.ndarray): Measurement data upon which to base prediction.

        Returns:
            y (numpy.ndarray): Prediction of x one timestep in the future.
        """
        check_is_fitted(self, "_coef_")
        if self._truncated:
            # project onto the retained directions, advance and lift back
            return x @ self._ur.conj() @ self._state_matrix_.T @ self._ur.T
        y = x @ self._state_matrix_.T
        return y

    def _compute_phi(self, x_col):
        """Compute phi(x) given x.

        Args:
            x_col (numpy.ndarray): Input data x.

        Returns:
            phi (numpy.ndarray): Value of phi(x).
        """
        if x_col.ndim == 1:
            x_col = x_col.reshape(-1, 1)
        phi = self._ur.conj().T @ x_col
        return phi

    def _compute_psi(self, x_col):
        """Compute psi(x) given x.

        Args:
            x_col (numpy.ndarray): Input data x.

        Returns:
            psi (numpy.ndarray): Value of psi(x).
        """
        # compute psi - one column if x is a row
        if x_col.ndim == 1:
            x_col = x_col.reshape(-1, 1)
        psi = self._tmp_compute_psi @ x_col
        return psi

    @property
    def coef_(self):
        """
        Weight vectors of the regression problem. Corresponds to [A].

        """
        check_is_fitted(self, "_coef_")
        return self._coef_

    @property
    def state_matrix_(self):
        """
        The mpEDMD state transition matrix.

        This is the transpose of the mpEDMD matrix K, so that it advances a
        column vector of dictionary values by one time step. With ``svd_rank``
        the vector holds the coordinates ``ur^* psi(x)`` of the dictionary
        values in the retained directions.

        Returns:
            numpy.ndarray: The state transition matrix.

        Raises:
            NotFittedError: If the regressor is not fitted yet.
        """
        check_is_fitted(self, "_state_matrix_")
        return self._state_matrix_

    @property
    def eigenvalues_(self):
        """
        The identified Koopman eigenvalues, which have modulus one.

        Returns:
            numpy.ndarray: The Koopman eigenvalues.

        Raises:
            NotFittedError: If the regressor is not fitted yet.
        """
        check_is_fitted(self, "_eigenvalues_")
        return self._eigenvalues_

    @property
    def eigenvectors_(self):
        """
        The eigenvectors of the state transition matrix.

        Returns:
            numpy.ndarray: The eigenvectors, one per column.

        Raises:
            NotFittedError: If the regressor is not fitted yet.
        """
        check_is_fitted(self, "_eigenvectors_")
        return self._eigenvectors_

    @property
    def unnormalized_modes(self):
        """
        The eigenvectors of the state transition matrix in the dictionary.

        These are ``ur @ eigenvectors_``. Without ``svd_rank`` they equal
        ``eigenvectors_``.

        Returns:
            numpy.ndarray: The unnormalized modes.

        Raises:
            NotFittedError: If the regressor is not fitted yet.
        """
        check_is_fitted(self, "_unnormalized_modes")
        return self._unnormalized_modes

    @property
    def ur(self):
        """
        The basis of the directions onto which the dictionary is projected.

        Without ``svd_rank`` this is the identity. With ``svd_rank`` its
        columns are orthonormal: they are the leading left singular vectors
        of the transposed weighted data, as for EDMD, and the projected
        dictionary is the dictionary times ``conj(ur)``.

        Returns:
            numpy.ndarray: The basis, with one direction per column.

        Raises:
            NotFittedError: If the regressor is not fitted yet.
        """
        check_is_fitted(self, "_ur")
        return self._ur


def _check_svd_rank(svd_rank):
    """Translate ``svd_rank`` into the value that pydmd's ``compute_svd`` takes.

    pydmd reads a number as "keep everything" unless it is zero, lies strictly
    between zero and one, or is a Python ``int`` of at least one, so that it
    reads a numpy integer as "keep everything" too. Here a numpy integer is a
    number of directions, and -1 and 1.0 are the only values that are accepted
    for "keep everything".

    Args:
        svd_rank: The parameter of :class:`MPEDMD`.

    Returns:
        None for no projection, -1 for all directions, 0 for the optimal hard
        threshold, a Python int for a number of directions, or a float in
        (0, 1) for a share of the energy.

    Raises:
        ValueError: If ``svd_rank`` is none of these.
    """
    if svd_rank is None:
        return None
    is_bool = isinstance(svd_rank, (bool, np.bool_))
    if isinstance(svd_rank, numbers.Real) and not is_bool:
        if svd_rank == -1 or svd_rank == 0:
            return int(svd_rank)
        if 0 < svd_rank < 1:
            return float(svd_rank)
        if isinstance(svd_rank, numbers.Integral):
            if svd_rank >= 1:
                return int(svd_rank)
        elif svd_rank == 1:
            return -1
    raise ValueError(
        "svd_rank must be None, -1, 0, a positive integer or a float in (0, 1]; "
        f"got {svd_rank!r}."
    )


def _leading_directions(psi_x, sqrt_w, svd_rank):
    """Orthonormal basis of the directions of the dictionary that are kept.

    Args:
        psi_x (numpy.ndarray): Dictionary evaluated at the snapshots, with shape
            (n_pairs, n_functions).
        sqrt_w (numpy.ndarray): Square roots of the quadrature weights, with
            shape (n_pairs, 1).
        svd_rank (int or float): A value returned by :func:`_check_svd_rank`
            other than None.

    Returns:
        numpy.ndarray: Left singular vectors of the transposed weighted
        dictionary matrix, as :class:`EDMD` stores them in ``ur``, with shape
        (n_functions, rank).

    Raises:
        ValueError: If the dictionary vanishes on the data.
    """
    weighted = sqrt_w * psi_x
    ur, singular_values, _ = compute_svd(weighted.T, svd_rank)
    # A singular value at rounding level would be divided by, and the unitary
    # factor would then hide that the result is noise. The threshold is the
    # one that numpy.linalg.matrix_rank applies.
    relative_tolerance = max(psi_x.shape) * np.finfo(float).eps
    tolerance = singular_values[0] * relative_tolerance
    rank = int(np.count_nonzero(singular_values > tolerance))
    if rank == 0:
        raise ValueError(
            "The dictionary vanishes on the data, so that no direction can be kept."
        )
    if svd_rank >= 1 and rank < svd_rank:
        warnings.warn(
            f"svd_rank={svd_rank} exceeds the numerical rank {rank} of the "
            f"dictionary on the data; {rank} directions are kept.",
            UserWarning,
            stacklevel=3,
        )
    removed = len(singular_values) - rank
    for message in _size_messages(
        weighted, singular_values[:rank], removed, relative_tolerance
    ):
        warnings.warn(message, UserWarning, stacklevel=3)
    return ur[:, :rank]


def _size_messages(weighted, singular_values, removed, relative_tolerance):
    """Texts of the warnings about sizes that harm a projected fit.

    The projection is that of the raw weighted data, so a function counts by
    its size on the data. Two consequences are reported. Independent functions
    are lost when they are much smaller than others. Rounding errors, which
    are about the machine precision times the largest singular value, are a
    large share of a retained direction with a small singular value.

    The size of the functions themselves is not reported. Small components
    next to large ones are ordinary for a field on a grid, where they do no
    harm, so that such a warning would mostly be noise.

    Args:
        weighted (numpy.ndarray): The weighted dictionary matrix.
        singular_values (numpy.ndarray): Singular values of the directions
            that are kept, the largest first.
        removed (int): Number of directions that the rank threshold removed.
        relative_tolerance (float): That threshold, relative to the largest
            singular value.

    Returns:
        list of str: The texts, of which there may be none.
    """
    messages = []
    rank = len(singular_values)
    if removed:
        # Removed directions belong to dependent functions, or to independent
        # functions that are much smaller than others. The rank of the columns
        # of unit norm, which the algorithm without svd_rank uses, tells the
        # two apart.
        independent = unit_column_rank(weighted)
        if independent > rank:
            messages.append(
                f"Only {rank} directions are kept, although {independent} "
                "dictionary functions are linearly independent on the data once "
                "they are scaled to unit norm. Functions that are smaller than "
                f"the largest ones by a factor of about {1 / relative_tolerance:.0e} "
                "or more are lost. If they matter, scale the state or the "
                "dictionary functions to a similar size."
            )
    eps = np.finfo(float).eps
    spread = singular_values[0] / singular_values[-1]
    if eps * spread > _REPORTED_ROUNDING_SHARE:
        messages.append(
            f"The singular values of the {rank} directions that are kept span a "
            f"factor of {spread:.1e}. Rounding errors, which are about {eps:.0e} "
            f"of the largest, are about {eps * spread:.0e} of the weakest. Keep "
            "fewer directions, or scale the dictionary functions to a similar "
            "size."
        )
    return messages
