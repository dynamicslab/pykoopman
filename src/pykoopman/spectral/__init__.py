"""Verification of computed Koopman spectra.

A finite matrix that approximates the Koopman operator always has
eigenvalues, and some of them may have nothing to do with the operator.
Residual dynamic mode decomposition (ResDMD) measures how well a candidate
eigenpair satisfies the eigenvalue equation on snapshot data.

For a dictionary :math:`\\psi_1, \\dots, \\psi_N`, snapshot pairs
:math:`(x_m, y_m = F(x_m))` and quadrature weights :math:`w_m`, let
:math:`\\Psi_X` and :math:`\\Psi_Y` hold the dictionary evaluated at the
:math:`x_m` and at the :math:`y_m`, one row per pair, and let
:math:`W = \\mathrm{diag}(w)`. With

.. math::
    G = \\Psi_X^* W \\Psi_X, \\quad A = \\Psi_X^* W \\Psi_Y, \\quad
    L = \\Psi_Y^* W \\Psi_Y,

the residual of a pair :math:`(\\lambda, g)` is

.. math::
    \\mathrm{res}(\\lambda, g)^2 = \\frac{g^* (L - \\lambda A^* -
    \\bar{\\lambda} A + |\\lambda|^2 G) g}{g^* G g},

the quadrature approximation of :math:`\\|(\\mathcal{K} - \\lambda)
\\psi_g\\| / \\|\\psi_g\\|` for :math:`\\psi_g = \\sum_j g_j \\psi_j`.

:func:`resdmd` computes the residuals of the eigenpairs of a fitted
:class:`pykoopman.Koopman` model. :func:`eigenpair_residuals`,
:func:`pseudospectrum`, :func:`pseudospectrum_from_matrices` and
:func:`galerkin_matrices` work on the matrices :math:`\\Psi_X` and
:math:`\\Psi_Y` directly.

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

from ._resdmd import eigenpair_residuals
from ._resdmd import galerkin_matrices
from ._resdmd import pseudospectrum
from ._resdmd import pseudospectrum_from_matrices
from ._resdmd import resdmd
from ._resdmd import ResDMDResult

__all__ = [
    "eigenpair_residuals",
    "galerkin_matrices",
    "pseudospectrum",
    "pseudospectrum_from_matrices",
    "resdmd",
    "ResDMDResult",
]
