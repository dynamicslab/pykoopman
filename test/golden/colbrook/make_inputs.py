"""Create the inputs of the MATLAB reference run.

Usage: python make_inputs.py OUTPUT_DIRECTORY

Writes inputs_duffing.mat, inputs_pendulum.mat and inputs_gauss_map.mat. Each
file holds the dictionary evaluated at the snapshots (PX) and one time step
later (PY), the quadrature weights (W, a scalar for uniform weights) and
points of the complex plane (z_pts, z_pts2). Also writes inputs_lorenz.mat,
which holds an observable along a Lorenz trajectory (g) and the sizes of the
delay-embedding dictionary that the MATLAB script builds from it. README.md in
this folder describes how the reference files were produced from them.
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


def lorenz_trajectory(n_samples, dt=0.1, substeps=100, transient=100.0):
    """Samples of a trajectory of the Lorenz system on its attractor.

    sigma = 10, beta = 8/3 and rho = 28, started at (1, 1, 1). The first
    ``transient`` time units are discarded, and the state is then stored every
    ``dt``. The integrator is the classical RK4 scheme with the step
    dt / substeps. It is written with plain Python floats, so that every step
    is a fixed sequence of IEEE operations and the samples can be recreated:
    for a chaotic system any difference in rounding grows.
    """
    sigma, beta, rho = 10.0, 8.0 / 3.0, 28.0
    h = dt / substeps

    def rhs(x, y, z):
        return sigma * (y - x), x * (rho - z) - y, x * y - beta * z

    def step(x, y, z):
        a1, b1, c1 = rhs(x, y, z)
        a2, b2, c2 = rhs(x + 0.5 * h * a1, y + 0.5 * h * b1, z + 0.5 * h * c1)
        a3, b3, c3 = rhs(x + 0.5 * h * a2, y + 0.5 * h * b2, z + 0.5 * h * c2)
        a4, b4, c4 = rhs(x + h * a3, y + h * b3, z + h * c3)
        return (
            x + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4),
            y + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4),
            z + h / 6 * (c1 + 2 * c2 + 2 * c3 + c4),
        )

    state = (1.0, 1.0, 1.0)
    for _ in range(round(transient / h)):
        state = step(*state)
    samples = np.empty((n_samples, 3))
    for i in range(n_samples):
        samples[i] = state
        for _ in range(substeps):
            state = step(*state)
    return samples


def delay_pairs(series, n_delays, n_pairs):
    """Delay-embedding dictionary of a scalar series.

    Column j of the first matrix holds series[m + j] for the snapshots
    m = 0, ..., n_pairs - 1, and the second matrix is one step later.
    """
    index = np.arange(n_pairs)[:, None] + np.arange(n_delays)[None, :]
    return series[index], series[index + 1]


def lorenz():
    """Lorenz system with delays of one observable as the dictionary.

    The setting of Lorenz_simple_example.m of the mpEDMD repository: the
    observable g = tanh((x y - 3 z) / 5), sampled every 0.1 time units, with
    500 delays and 10^4 snapshot pairs of weight 1/M. The trajectory comes
    from lorenz_trajectory and not from ode45, so it is another trajectory
    than the one of that script. The MATLAB script builds the dictionary from
    g, because two matrices of 10^4 x 500 numbers are too large to store.
    ``rank`` is the number of directions of the truncated run, and ``probe``
    holds vectors to which the mpEDMD matrix is applied.
    """
    n_delays, n_pairs = 500, 10**4
    x = lorenz_trajectory(n_pairs + n_delays)
    rng = np.random.default_rng(20261207)
    return {
        "g": np.tanh((x[:, 0] * x[:, 1] - 3 * x[:, 2]) / 5),
        "n_delays": float(n_delays),
        "n_pairs": float(n_pairs),
        "dt": 0.1,
        "rank": 15.0,
        "probe": rng.standard_normal((n_delays, 4)),
        "z_pts": np.array(
            [1.0, np.exp(0.5j), np.exp(2.0j), 0.9 * np.exp(1.0j), 0.5, 1.2]
        ),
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
    data = lorenz()
    path = output_directory / "inputs_lorenz.mat"
    scipy.io.savemat(path, data, oned_as="column")
    px, _ = delay_pairs(data["g"], int(data["n_delays"]), int(data["n_pairs"]))
    print(
        f"{path.name}: g {data['g'].shape}, PX {px.shape} {px.dtype}, "
        f"cond(sqrt(W) PX) = {np.linalg.cond(px):.3g}"
    )


if __name__ == "__main__":
    main(sys.argv[1])
