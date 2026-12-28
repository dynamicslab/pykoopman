"""Tests of the PDE solvers in pykoopman.common against known solutions.

Each function in CASES returns a solver and a known solution of its equation on
the grid of the solver, as a function of time.
"""
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from pykoopman.common import cqgle
from pykoopman.common import ks
from pykoopman.common import nlse
from pykoopman.common import vbe
from scipy.integrate import solve_ivp

# Neither this step nor a coefficient in CASES is a default value of rk4 or of a
# solver, so that a lost argument would show.
DT = 0.005


def burgers_wave():
    # Cole-Hopf: phi = 1 + b(t) cos(k x) with b(t) = 0.5 exp(-nu k**2 t) solves
    # the heat equation, so v = -2 nu phi_x / phi solves the Burgers equation.
    # So does u = c + v(x - c t, t), whose mean stays c.
    n, length, nu, c = 64, 5.0, 0.12, 0.7
    x = length * np.arange(n) / n
    k = 2 * np.pi / length

    def exact(t):
        b = 0.5 * np.exp(-nu * k**2 * t)
        phase = k * (x - c * t)
        return c + 2 * nu * k * b * np.sin(phase) / (1 + b * np.cos(phase))

    return vbe(n, x, dt=DT, nu=nu, L=length), exact


def small_ks_waves():
    # At an amplitude of 1e-10 the product u u_x is negligible. What remains is
    # u_t = -u_xx - nu u_xxxx, so cos(k x) grows at the rate k**2 - nu k**4.
    n, nu = 32, 0.15
    x = 2 * np.pi * np.arange(n) / n

    def exact(t):
        return 1e-10 * sum(
            np.exp((k**2 - nu * k**4) * t) * np.cos(k * x - k) for k in (1, 2, 3)
        )

    return ks(n, x, nu=nu, dt=DT), exact


def nlse_soliton():
    # sech(x) exp(i t / 2) solves the equation, and so does this copy of it that
    # moves at speed v. The domain holds three periods of exp(i v x), and at its
    # ends sech is down to 6e-10.
    n, length = 512, 44.0
    x = length * np.arange(n) / n
    v = 2 * np.pi * 3 / length

    def exact(t):
        distance = (x - v * t) % length - length / 2
        return np.exp(1j * (v * x + (1 - v**2) * t / 2)) / np.cosh(distance)

    return nlse(n, dt=DT, L=length), exact


def cqgle_plane_wave():
    # For u = a exp(i (q x - omega t)) the equation gives u_t / u. Its real part,
    # the growth rate, is zero for this gamma, and its imaginary part is -omega.
    n, length, a = 32, 10.0, 0.8
    tau, kappa, beta, nu, sigma = 0.06, -0.01, 0.5, -0.15, -0.2
    x = length * np.arange(n) / n
    q = -2 * np.pi * 4 / length
    gamma = tau * q**2 - kappa * q**4 - beta * a**2 - sigma * a**4
    omega = q**2 / 2 - a**2 - nu * a**4

    def exact(t):
        return a * np.exp(1j * (q * x - omega * t))

    model = cqgle(
        n,
        x,
        dt=DT,
        tau=tau,
        kappa=kappa,
        beta=beta,
        nu=nu,
        sigma=sigma,
        gamma=gamma,
        L=length,
    )
    return model, exact


CASES = [burgers_wave, small_ks_waves, nlse_soliton, cqgle_plane_wave]


def time_derivative(exact, t, h=1e-4):
    return (exact(t + h) - exact(t - h)) / (2 * h)


def solve_ode(rhs, y0, times):
    return solve_ivp(
        rhs, (0, times[-1]), y0, "DOP853", t_eval=times, rtol=1e-11, atol=1e-13
    ).y.T


@pytest.mark.parametrize("case", CASES)
def test_simulate_follows_the_exact_solution(case):
    model, exact = case()
    x0 = exact(0.0)

    X, t = model.simulate(x0, n_int=100, n_sample=25)

    assert_allclose(t, [0.125, 0.25, 0.375, 0.5])
    assert_allclose(X, [exact(s) for s in t], rtol=0, atol=1e-7 * np.abs(x0).max())
    assert_array_equal(model.collect_one_trajectory_data(x0, 100, 25), X)


@pytest.mark.parametrize("case", CASES)
def test_collect_one_step_data_discrete_advances_each_row_by_dt(case):
    model, exact = case()
    x0 = np.vstack([exact(0.0), exact(0.5)])

    X, Y = model.collect_one_step_data_discrete(x0)

    assert_array_equal(X, x0)
    expected = [exact(DT), exact(0.5 + DT)]
    assert_allclose(Y, expected, rtol=0, atol=1e-8 * np.abs(x0).max())


@pytest.mark.parametrize("case", [burgers_wave, nlse_soliton, cqgle_plane_wave])
def test_collect_data_continuous_returns_the_time_derivative_of_each_row(case):
    model, exact = case()
    x0 = np.vstack([exact(0.0), exact(0.5)])

    X, Y = model.collect_data_continuous(x0)

    assert_array_equal(X, x0)
    expected = [time_derivative(exact, 0.0), time_derivative(exact, 0.5)]
    assert_allclose(Y, expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "case, power", [(burgers_wave, 2), (nlse_soliton, 3), (cqgle_plane_wave, 5)]
)
def test_products_leave_out_wavenumbers_that_would_alias(case, power):
    # On n points a product of `power` waves with wavenumbers up to K folds back
    # onto these wavenumbers unless (power + 1) K < n. The ripple is above this
    # limit. The products have to leave it out, so it must not change the
    # derivative of the waves below the limit.
    model, exact = case()
    n = model.n_states
    k = n // (power + 1) + 3
    ripple = 0.1 * np.cos(2 * np.pi * k * np.arange(n) / n)

    y = model.sys(0, exact(0.0) + ripple, 0)

    error = np.fft.fft(y - time_derivative(exact, 0.0)) / n
    below = (power + 1) * np.abs(np.fft.fftfreq(n, 1 / n)) < n
    assert_allclose(error[below], 0, atol=1e-5)


@pytest.mark.parametrize("nu", [0.08, 0.4])
def test_ks_follows_an_independent_solution_of_its_galerkin_system(nu):
    # The coefficients c_k of u = sum c_k exp(i k x), |k| <= 5, satisfy
    #   c_k' = (k**2 - nu k**4) c_k - (i k / 2) sum_(p + q = k) c_p c_q.
    # For nu = 0.08, u is not resolved on 12 points, so aliasing would show. For
    # nu = 0.4, the wave k = 5 decays by a factor of exp(-1.1) in one step, which
    # tests the weights of the exponential time stepping.
    n = 12
    x = 2 * np.pi * np.arange(n) / n
    k = np.arange(-5, 6)
    waves = np.exp(1j * np.outer(k, x))
    u0 = 0.6 + 2 * np.sin(x) + np.cos(2 * x)

    def galerkin(t, c):
        return (k**2 - nu * k**4) * c - 0.5j * k * np.convolve(c, c, "same")

    X, _ = ks(n, x, nu=nu, dt=DT).simulate(u0, n_int=100, n_sample=25)

    c = solve_ode(galerkin, waves.conj() @ u0 / n, [0.125, 0.25, 0.375, 0.5])
    assert_allclose(X, (c @ waves).real, rtol=0, atol=1e-5)


def test_cqgle_wave_follows_its_amplitude_equation():
    # For u = a(t) exp(i x) on the default domain, |u| does not depend on x. The
    # equation with its default coefficients is then an ordinary differential
    # equation for a, in which u_xx contributes -(0.08 + 0.5i) a.
    def amplitude(t, a):
        cubic, quintic = abs(a) ** 2 * a, abs(a) ** 4 * a
        return (0.66 + 1j) * cubic - (0.1 + 0.1j) * quintic - (0.18 + 0.5j) * a

    n, a0 = 16, 0.8 + 0j
    x = 2 * np.pi * np.arange(n) / n
    wave = np.exp(1j * x)
    X, _ = cqgle(n, x, dt=DT).simulate(a0 * wave, n_int=200, n_sample=50)

    a = solve_ode(amplitude, [a0], [0.25, 0.5, 0.75, 1.0])
    assert_allclose(X, a * wave, rtol=0, atol=1e-8)


def test_small_waves_change_at_the_rates_of_the_default_coefficients():
    # On the default domain [0, 2 pi), exp(3 i x) has u_xx = -9 u. The nonlinear
    # terms are negligible at this amplitude, and the default nu of vbe is 0.1.
    n = 32
    x = 2 * np.pi * np.arange(n) / n
    wave = 1e-7 * np.exp(3j * x)

    rate = vbe(n, x, dt=DT).sys(0, wave.real, 0)
    assert_allclose(rate, -0.9 * wave.real, rtol=0, atol=1e-10)

    rate = nlse(n, dt=DT).sys(0, wave, 0)
    assert_allclose(rate, -4.5j * wave, rtol=0, atol=1e-10)
