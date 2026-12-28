"""Tests of Koopman models whose predictions are known exactly.

The next state of every system below is a linear function of the dictionary, so
least squares finds it without error. The expected values come from the matrices
and formulas that generate the data.
"""
from __future__ import annotations

import numpy as np
import pykoopman as pk
import pytest
from numpy.testing import assert_allclose
from pydmd import DMD
from pykoopman.observables import CustomObservables
from pykoopman.observables import Polynomial
from pykoopman.observables import RadialBasisFunction
from pykoopman.observables import RandomFourierFeatures
from pykoopman.observables import TimeDelay
from pykoopman.regression import EDMD
from pykoopman.regression import KDMD
from sklearn.gaussian_process.kernels import DotProduct
from sklearn.metrics import r2_score

A = np.array([[0.9, 0.5], [-0.4, 0.8]])  # a damped oscillation
CENTERS = np.array([[-0.8, -0.1, 0.4, 0.9], [0.5, -0.6, 0.8, -0.3]])  # one per column


def linear_trajectory(a, x0, n_steps):
    """Return x0 and the next n_steps states of x(k + 1) = a x(k), one per row."""
    return np.array([np.linalg.matrix_power(a, k) @ x0 for k in range(n_steps + 1)])


def assert_close(actual, expected):
    # The rounding errors of these tests stay below 2e-13.
    assert_allclose(actual, expected, rtol=0, atol=1e-10)


def assert_has_eigenvalues(model, eigenvalues):
    assert_close([np.abs(model.lamda_array - z).min() for z in eigenvalues], 0)


@pytest.mark.parametrize("data", ["trajectory", "pairs"])
@pytest.mark.parametrize(
    "make_observables",
    [
        lambda: Polynomial(degree=3),
        lambda: RadialBasisFunction("gauss", n_centers=4, centers=CENTERS),
        lambda: RadialBasisFunction("thinplate", n_centers=4, centers=CENTERS),
        lambda: RandomFourierFeatures(gamma=0.5, D=3, random_state=0),
        lambda: CustomObservables([lambda a: np.sin(a), lambda a, b: a * b]),
    ],
    ids=["polynomial", "gauss", "thinplate", "fourier", "custom"],
)
def test_dictionary_with_the_state_is_exact_on_a_linear_system(make_observables, data):
    # The functions are linearly independent on the data, so least squares finds the
    # rows x(k + 1) = A x(k) of the state, whatever the other functions are. These
    # rows hold for every state, not only for those in the data.
    rng = np.random.default_rng(0)
    model = pk.Koopman(observables=make_observables(), regressor=EDMD())
    if data == "trajectory":
        model.fit(linear_trajectory(A, [1.0, 0.3], 60))
    else:
        x = rng.uniform(-1, 1, (60, 2))
        model.fit(x, x @ A.T)
    new = rng.uniform(-1, 1, (10, 2))
    trajectory = linear_trajectory(A, new[0], 20)

    assert_close(model.predict(new), new @ A.T)
    simulated = model.simulate(trajectory[0], n_steps=20)
    assert np.isrealobj(simulated)
    assert_close(simulated, trajectory[1:])
    assert_close(model.C @ model.phi(new.T), new.T)
    assert_close(model.W @ model.psi(new.T), new.T)
    # If w is a left eigenvector of A, the linear function w x is an eigenfunction.
    assert_has_eigenvalues(model, np.linalg.eigvals(A))


def test_simulate_advances_the_observables_and_not_the_states():
    # The next state is a linear function of the dictionary, but the next value of
    # the product a b is not. So the result would change from the second step on if
    # simulate lifted every predicted state again.
    def lift(x):
        a, b = x.T
        return np.column_stack([np.ones(len(x)), a, b, a**2, a * b, b**2])

    x = np.random.default_rng(0).uniform(-1, 1, (60, 2))
    y = np.column_stack([0.9 * x[:, 0], 0.8 * x[:, 1] + 0.5 * x[:, 0] * x[:, 1]])
    model = pk.Koopman(observables=Polynomial(degree=2), regressor=EDMD()).fit(x, y)
    K = np.linalg.lstsq(lift(x), lift(y), rcond=None)[0]
    lifted = [lift(x[:1]) @ np.linalg.matrix_power(K, k) for k in range(1, 6)]

    assert_close(model.simulate(x[0], n_steps=5), np.vstack(lifted)[:, 1:3])


def test_time_delays_are_exact_on_a_damped_tone_with_an_offset():
    # The signal is a sum of three exponentials, so three delay coordinates determine
    # its next value, in the same way for any amplitude, phase and offset.
    def signal(amplitude, phase, offset):
        k = np.arange(60)
        tone = amplitude * 0.98**k * np.cos(0.6 * k + phase)
        return (tone + offset)[:, np.newaxis]

    model = pk.Koopman(observables=TimeDelay(delay=2, n_delays=2), regressor=EDMD())
    model.fit(signal(1.0, 0.0, 0.5))
    x = signal(-0.7, 1.0, 2.0)

    # The first window holds x[4], x[2] and x[0], and the first prediction is x[5].
    assert_close(model.predict(x[:-1]), x[5:])
    assert_close(model.simulate(x[:5], n_steps=20), x[5:25])
    assert_close(model.C @ model.phi(x.T), x[4:].T)
    assert_close(model.W @ model.psi(x.T), x[4:].T)
    assert_has_eigenvalues(model, [0.98 * np.exp(0.6j), 0.98 * np.exp(-0.6j), 1])

    assert_close(model.score(x), 1)
    assert_close(model.score(x[:-1], y=x[5:]), 1)
    with pytest.warns(UserWarning, match="first 4 entries of y were ignored"):
        score = model.score(x[:-1], y=x[1:])
    assert_close(score, 1)


def rank_two_system(kind):
    """Return modes, shape (5, 2), and the matrix that advances their amplitudes."""
    rng = np.random.default_rng(1)
    modes = rng.standard_normal((5, 2))
    if kind == "real":
        return modes, A
    modes = modes + 1j * rng.standard_normal((5, 2))
    return modes, np.diag(0.98 * np.exp([0.5j, -1.2j]))


@pytest.mark.parametrize(
    "make_regressor, kind",
    [
        (lambda: DMD(svd_rank=2), "real"),
        (lambda: DMD(svd_rank=2), "complex"),
        (lambda: EDMD(svd_rank=2), "real"),
        (lambda: EDMD(svd_rank=2), "complex"),
        # KDMD predicts only real data.
        (lambda: KDMD(svd_rank=2, kernel=DotProduct(sigma_0=0.0)), "real"),
    ],
    ids=["DMD-real", "DMD-complex", "EDMD-real", "EDMD-complex", "KDMD-real"],
)
def test_predict_and_score_follow_the_least_squares_operator(make_regressor, kind):
    modes, a = rank_two_system(kind)
    x = linear_trajectory(a, [1.0, 0.5], 40) @ modes.T
    # quiet=True, because KDMD warns about the condition number of such data.
    model = pk.Koopman(regressor=make_regressor(), quiet=True).fit(x)

    predicted = model.predict(x[:-1])
    assert np.isrealobj(predicted) == np.isrealobj(x)
    assert_close(predicted, x[1:])
    assert_close(model.score(x), 1)

    # The least squares operator is modes a pinv(modes). It also gives the
    # predictions, and with them the scores, for data that do not follow the model.
    noisy = x + 0.1 * np.random.default_rng(2).standard_normal(x.shape)
    truth = noisy[1:]
    prediction = noisy[:-1] @ (modes @ a @ np.linalg.pinv(modes)).T
    assert_close(model.predict(noisy[:-1]), prediction)
    for data in [(noisy,), (noisy[:-1], truth)]:
        assert_close(model.score(*data), r2_score(truth.real, prediction.real))
        # With this metric, score returns the two arrays that it compares.
        compared = model.score(*data, cast_as_real=False, metric=lambda *args: args)
        assert_close(compared, [truth, prediction])
    options = dict(multioutput="raw_values")  # one score per state
    expected = r2_score(truth.real, prediction.real, **options)
    assert_close(model.score(noisy, **options), expected)


def test_edmd_phi_and_psi_map_back_to_complex_states():
    modes, a = rank_two_system("complex")
    x = linear_trajectory(a, [1.0, 0.5], 40) @ modes.T
    model = pk.Koopman(regressor=EDMD(svd_rank=2)).fit(x)
    psi = model.psi(x.T)

    assert_close(model.C @ model.phi(x.T), x.T)
    assert_close(model.W @ psi, x.T)
    assert_close(model.regressor.unnormalized_modes @ psi, x.T)


def test_koopman_feature_names_describe_the_rows_of_ur_times_phi():
    observables = CustomObservables(
        [lambda a: a**2, lambda a, b: a * b],
        observable_names=[lambda s: f"{s}^2", lambda s, t: f"{s} {t}"],
    )
    model = pk.Koopman(observables=observables, regressor=EDMD())
    model.fit(linear_trajectory(A, [1.0, 0.3], 60))
    x = np.random.default_rng(0).uniform(-1, 1, (10, 2))
    a, b = x.T
    expected = {"a": a, "b": b, "a^2": a**2, "b^2": b**2, "a b": a * b}

    assert model.get_feature_names(["a", "b"]) == list(expected)
    assert model.get_feature_names() == ["x0", "x1", "x0^2", "x1^2", "x0 x1"]
    assert_close(model.ur @ model.phi(x.T), list(expected.values()))
