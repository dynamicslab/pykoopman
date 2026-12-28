"""Tests for models with a control input u, fitted with DMDc or EDMDc.

Most data come from known systems x[k + 1] = f(x[k], u[k]) that the model can match
exactly. Its A and B, eigenvalues, next states and simulated trajectories are then
compared with the system itself. The last tests check when a model needs u, ignores it
or refuses it.
"""
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pykoopman import Koopman
from pykoopman.common import torus_dynamics
from pykoopman.common.examples import rk4
from pykoopman.observables import Polynomial
from pykoopman.observables import RadialBasisFunction
from pykoopman.observables import TimeDelay
from pykoopman.regression import DMDc
from pykoopman.regression import EDMD
from pykoopman.regression import EDMDc

A = np.array([[0.9, 0.2], [-0.1, 0.8]])
B = np.array([[1.0, 0.0], [0.5, -0.4]])


def linear_step(x, u):
    return x @ A.T + u @ B.T


def trajectory(step, x0, u):
    """Return x with x[0] = x0 and x[k + 1] = step(x[k], u[k])."""
    x = [np.asarray(x0)]
    for u_k in u:
        x.append(step(x[-1], u_k))
    return np.array(x)


def assert_same_spectrum(actual, expected):
    assert_allclose(np.sort_complex(actual), np.sort_complex(expected), atol=1e-10)


@pytest.fixture(autouse=True)
def restore_global_generator():
    # data_drss and torus_dynamics use the global random generator of numpy.
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.fixture
def forced_trajectory():
    u = np.random.default_rng(0).uniform(-1, 1, (40, 2))
    return trajectory(linear_step, [1.0, -0.5], u), u


@pytest.mark.parametrize("case", ["trajectory", "shuffled pairs", "known B"])
def test_truncated_dmdc_recovers_a_forced_system_from_many_outputs(data_drss, case):
    # 50 outputs y = c x of a system with 5 states and 2 inputs: the outputs have
    # rank 5, and rank 7 together with the inputs.
    y, u, a, b, c = data_drss
    if case == "known B":
        regressor = DMDc(svd_rank=5, input_control_matrix=c @ b)
    else:
        regressor = DMDc(svd_rank=7, svd_output_rank=5)
    model = Koopman(regressor=regressor)
    if case == "shuffled pairs":
        order = np.random.default_rng(0).permutation(len(y) - 1)
        model.fit(y[:-1][order], y=y[1:][order], u=u[:-1][order])
    else:
        model.fit(y, u=u)

    # The columns of c are the outputs of the unit states. Without input, one step
    # turns them into c @ a.
    assert_allclose(model.C @ model.A @ model.phi(c), c @ a, atol=1e-10)
    assert_allclose(model.W @ model.lamda @ model.psi(c), c @ a, atol=1e-10)
    assert_allclose(model.C @ model.B, c @ b, atol=1e-10)
    assert_same_spectrum(model.lamda_array, np.linalg.eigvals(a))
    assert_allclose(model.simulate(y[0], u=u, n_steps=len(y) - 1), y[1:], atol=1e-10)
    assert_allclose(model.predict(y[:-1], u=u[:-1]), y[1:], atol=1e-10)


@pytest.mark.parametrize("known_b", [False, True], ids=["unknown B", "known B"])
def test_truncated_dmdc_projects_a_least_squares_fit(known_b):
    # Random pairs, which no linear system reproduces
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((2, 40, 6)) * [6, 5, 4, 3, 2, 1]
    u = rng.standard_normal((40, 1))

    def leading_svd(m, rank):
        left, s, right = np.linalg.svd(m, full_matrices=False)
        return left[:, :rank], s[:rank], right[:rank].T

    # The model is the fit in the leading singular vectors of its input data, projected
    # on those of the next states or, with a known B, on those of the states.
    if known_b:
        b = rng.standard_normal((6, 1))
        regressor = DMDc(svd_rank=3, input_control_matrix=b)
        left, s, right = leading_svd(x.T, 3)
        a = (y.T - b @ u.T) @ right / s @ left.T
        basis = left
    else:
        regressor = DMDc(svd_rank=4, svd_output_rank=3)
        left, s, right = leading_svd(np.hstack([x, u]).T, 4)
        a, b = np.hsplit(y.T @ right / s @ left.T, [6])
        basis = leading_svd(y.T, 3)[0]
    model = Koopman(regressor=regressor).fit(x, y=y, u=u)

    projection = basis @ basis.T
    fitted_a = model.ur @ model.A @ model.ur.T
    assert_allclose(fitted_a, projection @ a @ projection, atol=1e-10)
    assert_allclose(model.ur @ model.B, projection @ b, atol=1e-10)


def test_edmdc_follows_a_forced_system_with_more_outputs_than_states(data_drss):
    # The 50 outputs have rank 5, so many matrices [A, B] fit them equally well.
    y, u, _, _, _ = data_drss
    model = Koopman(regressor=EDMDc()).fit(y, u=u)

    assert_allclose(model.simulate(y[0], u=u, n_steps=len(y) - 1), y[1:], atol=1e-8)


@pytest.mark.parametrize("data", ["trajectory", "pairs from several trajectories"])
def test_edmdc_recovers_a_forced_linear_system_with_an_offset(data):
    offset = np.array([0.3, -0.2])

    def step(x, u):
        return linear_step(x, u) + offset

    rng = np.random.default_rng(0)
    model = Koopman(observables=Polynomial(degree=1), regressor=EDMDc())
    if data == "trajectory":
        u = rng.uniform(-1, 1, (60, 2))
        x = trajectory(step, [1.0, -0.5], u)
        # One row of u per row of x: fit leaves out the last row of u.
        model.fit(x[:-1], u=u)
    else:
        # 6 steps of 10 trajectories
        u = rng.uniform(-1, 1, (6, 10, 2))
        x = trajectory(step, rng.uniform(-1, 1, (10, 2)), u)
        model.fit(x[:-1].reshape(-1, 2), y=x[1:].reshape(-1, 2), u=u.reshape(-1, 2))

    # The dictionary is z = [1, x], and z[k + 1] = lifted_a z[k] + lifted_b u[k].
    lifted_a = np.vstack([[1, 0, 0], np.column_stack([offset, A])])
    lifted_b = np.vstack([[0, 0], B])
    assert_allclose(model.A, lifted_a, atol=1e-10)
    assert_allclose(model.B, lifted_b, atol=1e-10)
    assert_same_spectrum(model.lamda_array, [1, *np.linalg.eigvals(A)])

    # A trajectory that is not part of the training data
    u = rng.uniform(-1, 1, (40, 2))
    x = trajectory(step, [-1.0, 2.0], u)
    assert_allclose(model.simulate(x[0], u=u, n_steps=40), x[1:], atol=1e-10)
    assert_allclose(model.predict(x[:-1], u=u), x[1:], atol=1e-10)
    # One step without input
    unforced = (x @ A.T + offset).T
    assert_allclose(model.C @ model.A @ model.phi(x.T), unforced, atol=1e-10)
    assert_allclose(model.W @ model.lamda @ model.psi(x.T), unforced, atol=1e-10)


def test_edmdc_with_rbf_follows_the_forced_van_der_pol_oscillator():
    def step(x, u):
        # The defaults of rk4 are this oscillator and a time step of 0.01.
        return rk4(0, x.T, u[:, 0]).T

    # Samples and centers fill a box in which the trajectory below stays.
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 0.6, (500, 2))
    u = rng.uniform(-1, 1, (500, 1))
    y = step(x, u)
    side = np.linspace(0, 0.6, 5)
    centers = np.array(np.meshgrid(side, side)).reshape(2, -1)
    rbf = RadialBasisFunction(rbf_type="thinplate", centers=centers, n_centers=25)
    model = Koopman(observables=rbf, regressor=EDMDc()).fit(x, y=y, u=u)

    # The model is the least-squares fit of lift(y) by lift(x) and u.
    def lift(x):
        r = np.linalg.norm(x[:, np.newaxis] - centers.T, axis=2)
        return np.hstack([x, r**2 * np.log(r)])

    fit = np.linalg.lstsq(np.hstack([lift(x), u]), lift(y), rcond=None)[0]

    def lifted_step(z, u):
        return np.hstack([z, u]) @ fit

    assert_allclose(model.predict(x, u=u), lifted_step(lift(x), u)[:, :2], atol=1e-8)

    x0 = np.array([[0.3, 0.2]])
    push = np.ones((20, 1))
    simulated = model.simulate(x0[0], u=push, n_steps=20)
    lifted = trajectory(lifted_step, lift(x0)[0], push)
    assert_allclose(simulated, lifted[1:, :2], atol=1e-7)

    # The push moves the oscillator by 0.2, and the model misses it by 0.003.
    expected = trajectory(step, x0, push[:, np.newaxis])[1:, 0]
    assert_allclose(simulated, expected, atol=0.02)


@pytest.mark.parametrize("data", ["trajectory", "pairs"])
@pytest.mark.parametrize("name", ["DMDc", "DMDc with known B", "EDMDc"])
def test_time_delays_replace_the_unobserved_states_of_a_forced_system(name, data):
    # s[k + 1] = 1.2 s[k] - 0.5 s[k - 1] + 0.2 s[k - 2] + 0.7 u[k], written for the
    # state (s[k], s[k - 1], s[k - 2]). Only s[k] is observed.
    a = np.array([[1.2, -0.5, 0.2], [1, 0, 0], [0, 1, 0]])
    b = np.array([[0.7], [0], [0]])
    regressors = {
        "DMDc": DMDc(),
        "DMDc with known B": DMDc(svd_rank=3, input_control_matrix=b),
        "EDMDc": EDMDc(),
    }

    def step(x, u):
        return a @ x + b @ u

    rng = np.random.default_rng(0)
    u = rng.uniform(-1, 1, (60, 1))
    s = trajectory(step, [1.0, -0.5, 0.5], u)[:, :1]
    model = Koopman(observables=TimeDelay(n_delays=2), regressor=regressors[name])
    # s[2] is the first sample with both delays, so the input starts at u[2].
    if data == "trajectory":
        model.fit(s, u=u[2:])
    else:
        model.fit(s[:-1], y=s[1:], u=u[2:])

    # The dictionary is the state above, so the model has to be the system above.
    assert_allclose(model.ur @ model.A @ model.ur.T, a, atol=1e-10)
    assert_allclose(model.ur @ model.B, b, atol=1e-10)

    # A trajectory that is not part of the training data
    u = rng.uniform(-1, 1, (40, 1))
    x = trajectory(step, [-1.0, 2.0, 0.5], u)
    s = x[:, :1]
    assert_allclose(model.simulate(s[:3], u=u[2:], n_steps=38), s[3:], atol=1e-10)
    assert_allclose(model.predict(s[:-1], u=u[2:]), s[3:], atol=1e-10)
    # One step without input. Two of the three eigenvalues are complex.
    unforced = a[:1] @ x[2:].T
    assert_allclose(model.W @ model.lamda @ model.psi(s.T), unforced, atol=1e-10)


def test_dmdc_recovers_a_point_actuator_on_the_torus():
    np.random.seed(0)
    torus = torus_dynamics(n_states=16, sparsity=3, freq_max=3)
    torus.set_point_actuator(np.array([5, 11]))
    u = np.random.default_rng(0).standard_normal((100, 1))
    torus.advance_discrete_time(100, dt=0.1, u=u[:, 0])

    # The snapshots are a sum of 3 waves, each with a sine and a cosine part.
    model = Koopman(regressor=DMDc(svd_rank=7, svd_output_rank=6))
    model.fit(torus.X.T, u=u, dt=0.1)

    # The actuator is 1 at one of the 16**2 points. It drives the 3 waves only, each
    # with the amplitude 1 / 16**2 and its crest at the actuator.
    row, col = np.indices((16, 16))
    waves = [
        np.cos(2 * np.pi * (j * (row - 5) + k * (col - 11)) / 16) for j, k in torus.J
    ]
    expected = sum(waves) / 16**2
    assert_allclose((model.C @ model.B).reshape(16, 16), expected, atol=1e-10)
    omega = torus.damping + 2j * np.pi * torus.frequencies
    assert_same_spectrum(
        model.continuous_lamda_array, np.concatenate([omega, omega.conj()])
    )


@pytest.mark.parametrize("regressor", [DMDc, EDMDc])
def test_regressor_with_control_predicts_the_next_state(regressor, forced_trajectory):
    x, u = forced_trajectory
    model = regressor().fit(x, u=u)

    # coef_ is [A, B] in the coordinates of ur.
    assert_allclose(model.ur @ model.coef_, np.hstack([A @ model.ur, B]), atol=1e-10)
    modes = model.unnormalized_modes
    assert_allclose(A @ modes, modes * model.eigenvalues_, atol=1e-10)
    assert_allclose(model.predict(x[:-1], u), x[1:], atol=1e-10)
    # A single sample as 1-D arrays
    assert_allclose(np.ravel(model.predict(x[5], u[5])), x[6], atol=1e-10)


@pytest.mark.parametrize("regressor", [DMDc, EDMDc])
def test_predict_requires_u_after_a_fit_with_control(regressor, forced_trajectory):
    x, u = forced_trajectory
    model = Koopman(regressor=regressor()).fit(x, u=u)

    with pytest.raises(TypeError, match="u is required"):
        model.predict(x)


def test_predict_warns_and_ignores_u_after_a_fit_without_control():
    x = trajectory(linear_step, [1.0, -0.5], np.zeros((40, 2)))
    model = Koopman(regressor=EDMD()).fit(x)

    with pytest.warns(UserWarning, match="u were ignored"):
        predicted = model.predict(x[:-1], u=np.ones((40, 2)))
    assert_allclose(predicted, x[1:], atol=1e-10)


def test_fit_rejects_u_for_a_regressor_without_control(forced_trajectory):
    x, u = forced_trajectory

    with pytest.raises(ValueError, match="not DMDc or EDMDc"):
        Koopman(regressor=EDMD()).fit(x, u=u)
