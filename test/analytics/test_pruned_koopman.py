"""Tests for ModesSelectionPAD21 and PrunedKoopman on maps with known eigenpairs.

The linear map sends the states to combinations of the states. The other two maps do the
same with a larger set of functions: the constant, the states and some products of two
states. A model with these functions has exact eigenpairs with known eigenvalues. The
remaining products of two states become polynomials of a higher degree, so they add only
spurious eigenpairs.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pykoopman as pk
import pytest
from numpy.testing import assert_allclose
from pykoopman.analytics import ModesSelectionPAD21
from pykoopman.analytics import PrunedKoopman
from sklearn.gaussian_process.kernels import DotProduct

# The solver of the sweep has to converge. The ignored warnings announce changes in
# later versions of numpy and scikit-learn.
pytestmark = pytest.mark.filterwarnings(
    "error::sklearn.exceptions.ConvergenceWarning",
    "ignore::FutureWarning",
    "ignore::DeprecationWarning",
)

DT = 0.5
MU = 0.95 * np.exp(0.5j)


@pytest.fixture(autouse=True)
def restore_global_generator():
    # The solver of the sweep draws from the global random generator of numpy
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def linear(x):
    return x @ [[0.8, 0.0], [-0.05, 0.7]]


def triangular(x):
    return np.column_stack([0.9 * x[:, 0], 0.5 * x[:, 1] + 0.3 * x[:, 0] ** 2])


def rotation(x):
    z = MU * (x[:, 0] + 1j * x[:, 1])
    return np.column_stack([z.real, z.imag, 0.6 * x[:, 2] + 0.4 * x[:, 0] ** 2])


# Each map, its number of states, and the eigenvalues whose eigenfunctions make up
# the state
SYSTEMS = {
    "linear": (linear, 2, [0.8, 0.7]),
    "triangular": (triangular, 2, [0.9, 0.5, 0.9**2]),
    "rotation": (
        rotation,
        3,
        [MU, MU.conjugate(), 0.6, MU**2, MU.conjugate() ** 2, abs(MU) ** 2],
    ),
}


def trajectory(step, x0, n_samples):
    x = [x0[np.newaxis]]
    for _ in range(n_samples - 1):
        x.append(step(x[-1]))
    return {"t": DT * np.arange(n_samples), "x": np.vstack(x)}


def printed_table(capsys):
    """The numbers in the table that was just printed."""
    lines = capsys.readouterr().out.splitlines()
    rows = [line.split("|")[1:-1] for line in lines if line.startswith("|")]
    return np.array([[complex(cell) for cell in row] for row in rows[1:]])


@pytest.fixture(
    params=[
        ("linear", "DMD"),
        ("triangular", "EDMD"),
        ("triangular", "KDMD"),
        ("rotation", "EDMD"),
        ("rotation", "KDMD"),
    ],
    ids="-".join,
)
def case(request, capsys):
    system, regressor = request.param
    step, n_states, needed = SYSTEMS[system]
    if regressor == "DMD":
        model = pk.Koopman()
    elif regressor == "EDMD":
        polynomials = pk.observables.Polynomial(degree=2)
        model = pk.Koopman(observables=polynomials, regressor=pk.regression.EDMD())
    else:
        # The kernel (1 + x.y)^2 spans the same polynomials
        n_polynomials = (n_states + 1) * (n_states + 2) // 2
        kernel = DotProduct(sigma_0=1.0) ** 2
        model = pk.Koopman(
            regressor=pk.regression.KDMD(svd_rank=n_polynomials, kernel=kernel)
        )
    x = np.random.default_rng(0).uniform(-1, 1, (200, n_states))
    model.fit(x, step(x), dt=DT)

    starts = np.array([[0.8, -0.6, 0.3], [-0.7, 0.9, -0.5], [0.5, 0.4, 0.9]])
    validation = [
        trajectory(step, x0, n) for x0, n in zip(starts[:, :n_states], (30, 25, 20))
    ]
    analysis = ModesSelectionPAD21(
        model, validation, max_terms_allowed=len(model.lamda_array)
    )
    return SimpleNamespace(
        step=step,
        x=x,
        needed=needed,
        # The constant is an exact eigenfunction too, but not a part of the state
        exact=needed if regressor == "DMD" else [1.0, *needed],
        analysis=analysis,
        qr_table=printed_table(capsys),
    )


def assert_same_eigenvalues(actual, expected):
    # In any order: the expected values are far apart, so each has its own partner
    assert len(actual) == len(expected)
    distance = np.abs(np.subtract.outer(expected, actual)).min(axis=1)
    assert_allclose(distance, 0, atol=1e-10)


def test_exact_eigenpairs_rank_first(case):
    k = len(case.exact)
    _, eigenvalues, q, r = case.qr_table.T

    assert_same_eigenvalues(eigenvalues[:k], case.exact)
    assert_allclose(q[:k], 0, atol=1e-10)
    assert np.all(q[k:].real > 0.1)
    # The best k eigenfunctions reconstruct the state
    assert_allclose(r[k - 1], 0, atol=1e-10)


def test_pruned_model_keeps_the_needed_eigenpairs_and_predicts_the_map(case, capsys):
    # The sweep starts from the largest alpha, so row 1 belongs to 1e-8
    case.analysis.sweep_among_best_L_modes(
        L=len(case.exact),
        ALPHA_RANGE=np.array([1e-8, 10.0]),
        save_figure=False,
        plot=False,
    )
    pruned = case.analysis.prune_model(i_alpha=1, x_train=case.x)

    _, _, n_kept, error = printed_table(capsys).T
    # alpha = 10 drops every function, so nothing is left of the state
    assert list(n_kept) == [0, len(case.needed)]
    assert_allclose(error, [1, 0], atol=1e-10)
    assert_same_eigenvalues(pruned.lamda_array, case.needed)
    x = np.random.default_rng(1).uniform(-1, 1, (50, case.x.shape[1]))
    assert_allclose(pruned.W @ pruned.psi(x.T), x.T, atol=1e-10)
    assert np.isrealobj(pruned.predict(x))
    assert_allclose(pruned.predict(x), case.step(x), atol=1e-10)
    assert_allclose(pruned.predict(x[0]), case.step(x[:1]), atol=1e-10)


def test_truncation_threshold_drops_a_weak_eigenfunction(capsys):
    # x2 is the sum of the eigenfunctions f1 = x2 - b x1^2 and f2 = b x1^2. At the start
    # of this trajectory f2 is 0.2 times as large as f1, so a threshold of 0.6 drops it.
    polynomials = pk.observables.Polynomial(degree=2)
    model = pk.Koopman(observables=polynomials, regressor=pk.regression.EDMD())
    x = np.random.default_rng(0).uniform(-1, 1, (200, 2))
    model.fit(x, triangular(x), dt=DT)
    validation = [trajectory(triangular, np.array([0.4, -0.6]), 30)]

    # The model has 6 eigenfunctions, 4 of them exact
    analysis = ModesSelectionPAD21(
        model, validation, truncation_threshold=0.6, max_terms_allowed=4
    )
    assert len(printed_table(capsys)) == 4
    analysis.sweep_among_best_L_modes(
        L=4, ALPHA_RANGE=np.array([1e-8]), save_figure=False, plot=False
    )
    pruned = analysis.prune_model(i_alpha=0, x_train=x)

    assert_same_eigenvalues(pruned.lamda_array, [0.9, 0.5])
    # W is the least squares fit of the training data to the functions that are left
    b = 0.3 / (0.9**2 - 0.5)
    left = np.column_stack([x[:, 0], x[:, 1] - b * x[:, 0] ** 2])
    fit = left @ np.linalg.lstsq(left, x, rcond=None)[0]
    assert_allclose((pruned.W @ pruned.psi(x.T)).T, fit, atol=1e-10)


def test_q_r_and_validate_match_their_definitions(capsys):
    # This model has the eigenfunctions x1 and x2 (up to their signs) with the
    # eigenvalues 0.9 and 0.5. In the validation data x2 agrees with the model, but x1
    # is multiplied by 0.8 in each step.
    x = np.random.default_rng(0).uniform(-1, 1, (20, 2))
    model = pk.Koopman().fit(x, x * [0.9, 0.5], dt=DT)
    validation, q, r = [], [], []
    for n in (4, 9):
        k = np.arange(n)
        x1, x2 = 0.8**k, 0.5**k
        validation.append({"t": DT * k, "x": np.column_stack([x1, x2])})
        # Q of x1: the largest error of the model, divided by the root of the time
        # average of x1^2, a sum over the n samples divided by the n - 1 time steps
        q.append(np.max(np.abs(x1 - 0.9**k)) / np.sqrt(np.sum(x1**2) / (n - 1)))
        # R(1): the relative error of the state when a multiple of x2 replaces x1
        residual = x1 - x2 * (x1 @ x2) / (x2 @ x2)
        r.append(np.linalg.norm(residual) / np.linalg.norm([x1, x2]))

    analysis = ModesSelectionPAD21(model, validation, max_terms_allowed=2)

    _, eigenvalues, printed_q, printed_r = printed_table(capsys).T
    assert_allclose(eigenvalues, [0.5, 0.9], atol=1e-10)
    assert_allclose(printed_q, [0, np.mean(q)], atol=1e-10)
    assert_allclose(printed_r, [np.mean(r), 0], atol=1e-10)
    # validate and validity_check give the norm of the same error, here for x2 and x1
    # in the last run
    t, x = validation[-1]["t"], validation[-1]["x"]
    errors = [0, np.linalg.norm(x1 - 0.9**k)]
    assert_allclose(np.sort(analysis.validate(t, x)), errors, atol=1e-10)
    assert_allclose(model.validity_check(t, x)[1], errors, atol=1e-10)


def test_pruned_model_refuses_a_model_with_control():
    # Its predictions would leave out the input
    rng = np.random.default_rng(0)
    model = pk.Koopman(regressor=pk.regression.EDMDc())
    model.fit(rng.uniform(-1, 1, (20, 2)), u=rng.uniform(-1, 1, (20, 1)))

    with pytest.raises(NotImplementedError):
        PrunedKoopman(model, np.array([0, 1]), dt=1)
