"""module for measure-preserving extended dmd"""
from __future__ import annotations

import numpy as np
import scipy.linalg
from sklearn.utils.validation import check_is_fitted

from ..common._weighted import check_snapshot_pair
from ..common._weighted import weighted_qr
from ._base import BaseRegressor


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

    The dictionary must be linearly independent on the data, because the
    algorithm applies no rank truncation. Data on a lower-dimensional set, for
    example a single periodic orbit, make a polynomial dictionary dependent,
    and ``fit`` then raises an error.

    The eigenvalues in ``eigenvalues_`` come from the unitary factor and are
    accurate to about the condition number of the dictionary on the data times
    the machine precision. Eigenvalues that are recomputed from
    ``state_matrix_`` lose accuracy with the square of that condition number.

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
            shape (n_input_features_, n_input_features_).
        _eigenvalues_ (numpy.ndarray): Eigenvalues of the mpEDMD matrix. They
            have modulus one.
        _eigenvectors_ (numpy.ndarray): Eigenvectors of ``state_matrix_``.
        _unnormalized_modes (numpy.ndarray): The same eigenvectors, since no
            rank truncation is applied.
        n_samples_ (int): Number of rows of the data passed to ``fit``.
        n_input_features_ (int): Number of dictionary functions.
    """

    def __init__(self):
        """Initialize the mpEDMD regressor, which has no parameters."""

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
            ValueError: If the data or weights are invalid, or if the dictionary
                is rank deficient on the data. The data must contain at least
                as many snapshot pairs as there are dictionary functions.
        """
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
        self.n_samples_, self.n_input_features_ = x.shape

        q, r = weighted_qr(psi_x, sqrt_w)
        # T = R^{-H} psi_y^H sqrt(W) Q, from the triangular system R^H T = (...)
        t = scipy.linalg.solve_triangular(r, (sqrt_w * psi_y).conj().T @ q, trans="C")
        u, _, vh = scipy.linalg.svd(t)
        polar_factor = vh.conj().T @ u.conj().T
        # The complex Schur form of a unitary matrix is diagonal, and its
        # Schur vectors are an orthonormal basis of eigenvectors.
        schur_form, schur_vectors = scipy.linalg.schur(polar_factor, output="complex")

        # K = R^{-1} V U^H R acts on rows; its transpose acts on columns
        self._state_matrix_ = scipy.linalg.solve_triangular(r, polar_factor @ r).T
        self._coef_ = self._state_matrix_
        self._eigenvalues_ = np.diag(schur_form).copy()
        self._eigenvectors_ = r.T @ schur_vectors.conj()
        self._ur = np.eye(self.n_input_features_)
        self._unnormalized_modes = self._eigenvectors_
        # Row j holds the dictionary coefficients of eigenfunction j. This is
        # the inverse of the eigenvector matrix, computed without inverting it.
        self._tmp_compute_psi = scipy.linalg.solve_triangular(r, schur_vectors).T

        return self

    def predict(self, x):
        """Predict the next timestep based on the given data.

        Args:
            x (numpy.ndarray): Measurement data upon which to base prediction.

        Returns:
            y (numpy.ndarray): Prediction of x one timestep in the future.
        """
        check_is_fitted(self, "_coef_")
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
        column vector of dictionary values by one time step.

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
        The eigenvectors of the state transition matrix.

        mpEDMD applies no rank truncation, so these equal ``eigenvectors_``.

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
        The projection matrix, which is the identity for mpEDMD.

        Returns:
            numpy.ndarray: The identity matrix.

        Raises:
            NotFittedError: If the regressor is not fitted yet.
        """
        check_is_fitted(self, "_ur")
        return self._ur
