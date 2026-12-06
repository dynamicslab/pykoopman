"""Create the inputs of the MATLAB reference run.

Usage: python make_inputs.py OUTPUT_DIRECTORY

Writes inputs_duffing.mat, inputs_pendulum.mat and inputs_gauss_map.mat. Each
file holds the dictionary evaluated at the snapshots (PX) and one time step
later (PY), the quadrature weights (W, a scalar for uniform weights) and
points of the complex plane (z_pts, z_pts2). README.md in this folder
describes how the reference files were produced from them.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pykoopman as pk
import scipy.io


def rk4_flow(rhs, states, time, n_steps):
    """Advance all states by ``time`` with ``n_steps`` classical RK4 steps."""
    h = time / n_steps
    for _ in range(n_steps):
        k1 = rhs(states)
        k2 = rhs(states + 0.5 * h * k1)
        k3 = rhs(states + 0.5 * h * k2)
        k4 = rhs(states + h * k3)
        states = states + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return states


def complex_grid(n=10, half_width=1.2):
    """A square grid of n * n points centred at the origin."""
    axis = np.linspace(-half_width, half_width, n)
    return (axis[None, :] + 1j * axis[:, None]).ravel()


def duffing():
    """Damped Duffing oscillator of the book example, polynomial dictionary.

    x1' = x2, x2' = -0.3 x2 + x1 - x1^3, time step 0.3, as in
    chapter_11/damped_Duffing_oscillator_example.m. The dictionary is
    pykoopman's Polynomial(degree=4), so the fixture can also be used to test
    a fitted Koopman model. All snapshot pairs have the weight 1/M.
    """
    rng = np.random.default_rng(20261206)
    x = rng.uniform(-1.5, 1.5, (300, 2))

    def rhs(s):
        return np.column_stack([s[:, 1], -0.3 * s[:, 1] + s[:, 0] - s[:, 0] ** 3])

    y = rk4_flow(rhs, x, 0.3, 30)
    observables = pk.observables.Polynomial(degree=4).fit(x)
    return {
        "X": x,
        "Y": y,
        "PX": observables.transform(x),
        "PY": observables.transform(y),
        "W": 1.0 / len(x),
        "z_pts": complex_grid(),
        "z_pts2": np.array([0.9 + 0.2j, 0.5, -0.3 + 0.6j, 1.0, 0.2 - 0.8j]),
    }


def pendulum():
    """Nonlinear pendulum on a Gauss-Legendre grid, complex dictionary.

    x1' = x2, x2' = -sin(x1), time step 0.5. The flow preserves area and the
    quadrature weights are not uniform. The dictionary
    exp(i k x1) exp(-(x2 - c)^2 / 2 + i c x2) is complex, and the phase in x2
    makes its Gram matrix complex as well.
    """
    nodes, weights = np.polynomial.legendre.leggauss(14)
    grid_1, grid_2 = np.meshgrid(np.pi * nodes, 2.5 * nodes, indexing="ij")
    x = np.column_stack([grid_1.ravel(), grid_2.ravel()])
    w = np.outer(np.pi * weights, 2.5 * weights).ravel()

    def rhs(s):
        return np.column_stack([s[:, 1], -np.sin(s[:, 0])])

    def dictionary(s):
        wavenumbers = np.arange(-2, 3)
        centres = np.array([-1.5, 0.0, 1.5])
        fourier = np.exp(1j * np.outer(s[:, 0], wavenumbers))
        momentum = s[:, 1:2]
        bumps = np.exp(-0.5 * (momentum - centres) ** 2 + 1j * centres * momentum)
        return (fourier[:, :, None] * bumps[:, None, :]).reshape(len(s), -1)

    y = rk4_flow(rhs, x, 0.5, 50)
    return {
        "X": x,
        "Y": y,
        "PX": dictionary(x),
        "PY": dictionary(y),
        "W": w,
        "z_pts": complex_grid(),
        "z_pts2": np.exp(1j * np.array([0.0, 0.4, 1.3, 2.9])),
    }


def gauss_map():
    """Gauss iterated map on [-1, 0] with a Legendre dictionary.

    F(x) = exp(-2 x^2) - 1 - exp(-2), 60 Gauss-Legendre nodes with their
    weights. The Koopman operator of this map is far from normal.
    """
    nodes, weights = np.polynomial.legendre.leggauss(60)
    x = (nodes - 1) / 2
    y = np.exp(-2 * x**2) - 1 - np.exp(-2.0)

    def dictionary(s):
        return np.polynomial.legendre.legvander(2 * s + 1, 15)

    return {
        "X": x[:, None],
        "Y": y[:, None],
        "PX": dictionary(x),
        "PY": dictionary(y),
        "W": weights / 2,
        "z_pts": complex_grid(),
        "z_pts2": np.array([1.0, 0.5 + 0.5j, -0.2, 0.1j]),
    }


def main(output_directory):
    output_directory = pathlib.Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    for make in (duffing, pendulum, gauss_map):
        data = make()
        path = output_directory / f"inputs_{make.__name__}.mat"
        scipy.io.savemat(path, data, oned_as="column")
        px = data["PX"]
        sqrt_w = np.sqrt(np.broadcast_to(data["W"], (px.shape[0],)))[:, None]
        print(
            f"{path.name}: PX {px.shape} {px.dtype}, "
            f"cond(sqrt(W) PX) = {np.linalg.cond(sqrt_w * px):.3g}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
