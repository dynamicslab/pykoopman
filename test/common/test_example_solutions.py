"""Tests of the example systems in pykoopman.common against known solutions.

The expected values are worked out by hand, or come from a closed form or from
scipy.integrate.solve_ivp.
"""
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from pykoopman.common import advance_linear_system
from pykoopman.common import Linear2Ddynamics
from pykoopman.common import lorenz
from pykoopman.common import rev_dvdp
from pykoopman.common import slow_manifold
from pykoopman.common import torus_dynamics
from pykoopman.common import vdp_osc
from pykoopman.common.examples import forced_duffing
from pykoopman.common.examples import square_wave
from scipy.integrate import solve_ivp

ACTUATOR = (2, 5)


@pytest.fixture
def torus():
    # The constructor draws the wavenumbers J, the frequencies, the damping and
    # the initial coefficients IC from the global random generator. With seed 10,
    # J = (1, 3), (4, 3), (3, 2), so a swap of rows and columns shows.
    state = np.random.get_state()
    np.random.seed(10)
    torus = torus_dynamics(n_states=16, sparsity=3, freq_max=3)
    np.random.set_state(state)
    torus.set_point_actuator(np.array(ACTUATOR))
    return torus


def torus_waves(torus, origin):
    """Inverse Fourier transform of a unit coefficient at each wavenumber J[k].

    One column per wavenumber. The waves are shifted from the grid point (0, 0)
    to `origin`.
    """
    n = torus.n_states
    row, col = np.indices((n, n)).reshape(2, -1)
    phase = np.outer(row - origin[0], torus.J[:, 0])
    phase += np.outer(col - origin[1], torus.J[:, 1])
    return np.exp(2j * np.pi * phase / n) / n**2


def test_torus_b_and_bhat_are_a_fourier_pair(torus):
    p, q = ACTUATOR
    impulse = np.zeros((16, 16))
    impulse[p, q] = 1.0
    j, k = np.indices((16, 16))
    transform = np.exp(-2j * np.pi * (j * p + k * q) / 16)

    assert_array_equal(torus.B, impulse)
    assert_allclose(torus.Bhat, transform, rtol=0, atol=1e-12)

    torus.set_control_matrix_fourier(3 * transform)

    assert_array_equal(torus.Bhat, 3 * transform)
    assert_allclose(torus.B, 3 * impulse, rtol=0, atol=1e-12)


def test_torus_accepts_an_actuator_only_inside_the_grid(torus):
    for position in [(0, 0), (15, 15)]:
        torus.set_point_actuator(np.array(position))
        assert torus.B[position] == 1

    for position in [(16, 0), (3, -1)]:
        with pytest.raises(ValueError, match="inside of domain"):
            torus.set_point_actuator(np.array(position))


def test_torus_modes_are_the_waves_of_its_active_wavenumbers(torus):
    expected = torus_waves(torus, (0, 0)).real

    assert_allclose(torus.modes, expected, rtol=0, atol=1e-13)


def test_torus_b_effective_is_the_part_of_b_on_the_active_modes(torus):
    expected = torus_waves(torus, ACTUATOR).sum(axis=1)

    assert_allclose(torus.B_effective, expected.reshape(16, 16), rtol=0, atol=1e-13)


def test_torus_forced_response_is_a_sum_of_impulse_responses(torus):
    n_samples, dt = 40, 0.1
    t = dt * np.arange(n_samples)
    u = np.random.default_rng(1).standard_normal(n_samples)
    rates = torus.damping + 2j * np.pi * torus.frequencies
    evolution = np.exp(np.outer(rates, t))
    free = ((torus_waves(torus, (0, 0)) * torus.IC) @ evolution).real
    impulse_response = (torus_waves(torus, ACTUATOR) @ evolution).real

    torus.advance_discrete_time(n_samples, dt, u)

    # The input u[m] acts on the samples from m + 1 on.
    forced = free.copy()
    for m in range(n_samples - 1):
        forced[:, m + 1 :] += u[m] * impulse_response[:, : n_samples - 1 - m]
    assert_allclose(torus.X, forced, rtol=0, atol=1e-13)
    assert_allclose(torus.time_vector, t)

    # Without an input the actuator has no effect.
    torus.advance_discrete_time(n_samples, dt)
    assert_allclose(torus.X, free, rtol=0, atol=1e-13)


def test_slow_manifold_follows_its_exact_flow():
    # For mu = -0.1 and la = -0.7, b = la / (la - 2 mu) = 1.4. x1 decays at the
    # rate mu, and the distance x2 - b x1**2 from the manifold at the rate la.
    model = slow_manifold(mu=-0.1, la=-0.7, dt=0.02)
    x0 = np.array([[2.0, -1.0, 0.5], [-4.0, 0.5, 3.0]])

    def flow(t):
        x1 = x0[0] * np.exp(-0.1 * t)
        x2 = 1.4 * x1**2 + (x0[1] - 1.4 * x0[0] ** 2) * np.exp(-0.7 * t)
        return np.array([x1, x2])

    # Three columns for the three trajectories at one time, then the next time.
    states = np.hstack([flow(0.02 * step) for step in range(51)])
    X, Y = model.collect_data_discrete(x0, 50)

    assert model.b == pytest.approx(1.4)
    assert_allclose(X, states[:, :-3], rtol=0, atol=1e-8)
    assert_allclose(Y, states[:, 3:], rtol=0, atol=1e-8)
    assert_allclose(model.simulate(x0, 50), states[:, 3:], rtol=0, atol=1e-8)


def test_slow_manifold_derivative_and_output_match_hand_values():
    model = slow_manifold()
    x0 = np.array([[2.0, -1.0], [-4.0, 0.5]])

    X, Y = model.collect_data_continuous(x0)

    # (mu x1, la (x2 - x1**2)) with the default mu = -0.05 and la = -1, and
    # x1**2 + x2
    assert_array_equal(X, x0)
    assert_allclose(Y, [[-0.1, 0.05], [8.0, 0.5]])
    assert_allclose(model.output(x0), [0.0, 1.5])


def test_forced_duffing_matches_scipy_with_the_input_held_over_each_step():
    n_int, n_traj, dt = 20, 3, 0.02
    d, alpha, beta = 0.3, -1.2, 0.8
    rng = np.random.default_rng(0)
    x0 = rng.uniform(-1, 1, (2, n_traj))
    u = rng.uniform(-1, 1, (n_int, n_traj))

    def rhs(t, x, u):
        x1, x2 = x.reshape(2, n_traj)
        return np.append(x2, -d * x2 - alpha * x1 - beta * x1**3 + u)

    states = [x0]
    for held in u:
        step = solve_ivp(
            rhs, (0, dt), states[-1].ravel(), args=(held,), rtol=1e-11, atol=1e-11
        )
        states.append(step.y[:, -1].reshape(2, n_traj))
    states = np.hstack(states)

    model = forced_duffing(dt, d, alpha, beta)
    X, Y = model.collect_data_discrete(x0, n_int, u)

    assert_allclose(X, states[:, :-n_traj], rtol=0, atol=1e-8)
    assert_allclose(Y, states[:, n_traj:], rtol=0, atol=1e-8)
    assert_allclose(model.simulate(x0, n_int, u), states[:, n_traj:], rtol=0, atol=1e-8)


def test_forced_duffing_derivative_matches_hand_values():
    model = forced_duffing(dt=0.01, d=0.5, alpha=-1.0, beta=2.0)
    x0 = np.array([[1.0, 2.0], [0.5, -1.0]])

    X, Y = model.collect_data_continuous(x0, np.array([0.1, -0.2]))

    # (x2, -d x2 - alpha x1 - beta x1**3 + u)
    assert_array_equal(X, x0)
    assert_allclose(Y, [[0.5, -1.0], [-1.15, -13.7]])


def test_lorenz_derivative_matches_hand_values():
    # (sigma (y - x), x (rho - z) - y, x y - beta z) at (2, 5, 3)
    assert_allclose(lorenz([2, 5, 3], 0), [30, 45, 2])
    assert_allclose(lorenz([2, 5, 3], 0, sigma=2, beta=3, rho=5), [6, -1, 1])


def test_vdp_osc_derivative_matches_hand_values():
    # (2 x2, -0.8 x1 + 2 x2 - 10 x1**2 x2 + u)
    x = np.array([[1.0, 2.0], [0.5, -1.0]])

    assert_allclose(vdp_osc(0, x, np.array([0.1, -0.2])), [[1.0, -2.0], [-4.7, 36.2]])


def test_rev_dvdp_step_matches_hand_values():
    # (x1 - dt x2, x2 + dt (x1 - x2 + x1**2 x2)), by default with dt = 0.1
    x = np.array([[1.0, 2.0], [0.5, -1.0]])

    assert_allclose(rev_dvdp(0, x), [[0.95, 2.1], [0.6, -1.1]])
    assert_allclose(rev_dvdp(0, x, dt=0.2), [[0.9, 2.2], [0.7, -1.2]])


def test_linear_2d_dynamics_collects_all_trajectories_step_by_step():
    # x1 -> 0.8 x1 - 0.05 x2 and x2 -> 0.7 x2, two steps from (1, 1) and (0, 2)
    x0 = np.array([[1.0, 0.0], [1.0, 2.0]])

    X, Y = Linear2Ddynamics().collect_data(x0, n_int=2, n_traj=2)

    assert_allclose(X, [[1.0, 0.0, 0.75, -0.1], [1.0, 2.0, 0.7, 1.4]])
    assert_allclose(Y, [[0.75, -0.1, 0.565, -0.15], [0.7, 1.4, 0.49, 0.98]])


def test_advance_linear_system_without_c_outputs_the_states():
    # x1 -> 1.5 x1 + u and x2 -> 0.1 x2 from (4, 7), with one input as a 1-D array
    A, B = np.array([[1.5, 0], [0, 0.1]]), np.array([[1], [0]])

    x, y = advance_linear_system(np.array([4, 7]), np.array([-4, -2, 1]), 4, A, B)

    assert_allclose(x, [[4, 7], [2, 0.7], [1, 0.07], [2.5, 0.007]])
    assert_array_equal(y, x)


def test_square_wave_has_a_period_of_60_steps():
    # The steps 15, 45, 75, ..., where the cosine is zero, are left out.
    steps = np.array([step for step in range(180) if step % 30 != 15])

    values = [square_wave(step) for step in steps]

    assert_array_equal(values, np.sign(np.cos(2 * np.pi * steps / 60)))
