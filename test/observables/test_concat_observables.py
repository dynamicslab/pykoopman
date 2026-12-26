"""Tests for composed observables (obs1 + obs2, ConcatObservables).

The docstring of ConcatObservables: only the first observable that contains
the state keeps it, and only the first polynomial with include_bias=True keeps
the bias; later copies are removed.
"""
from __future__ import annotations

import numpy as np
import pykoopman as pk
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from pykoopman.observables import CustomObservables
from pykoopman.observables import Identity
from pykoopman.observables import Polynomial
from pykoopman.observables import RandomFourierFeatures
from pykoopman.observables import TimeDelay


@pytest.fixture
def x2d():
    return np.random.default_rng(0).standard_normal((50, 2))


def tutorial_composition():
    # The composition of docs/tutorial_compose_observables.ipynb
    custom = CustomObservables(
        [lambda a: np.sin(a), lambda a: np.cos(a), lambda a, b: np.exp(a) * np.cos(b)],
        observable_names=[
            lambda s: f"sin({s})",
            lambda s: f"cos({s})",
            lambda s, t: f"e^({s})cos({t})",
        ],
    )
    return (
        Polynomial(degree=1)
        + custom
        + TimeDelay(delay=5, n_delays=2)
        + RandomFourierFeatures(include_state=False, gamma=0.01, D=2, random_state=0)
        + RandomFourierFeatures(include_state=True, gamma=0.1, D=3, random_state=0)
    )


@pytest.mark.parametrize(
    "composed, alone",
    [
        (
            lambda: Polynomial(degree=1) + Polynomial(degree=2),
            lambda: Polynomial(degree=2),
        ),
        (
            lambda: TimeDelay(delay=1, n_delays=2) + Identity(),
            lambda: TimeDelay(delay=1, n_delays=2),
        ),
        (lambda: Identity() + Identity(), lambda: Identity()),
    ],
    ids=["poly1+poly2", "delay+identity", "identity+identity"],
)
def test_concat_drops_a_repeated_state_and_bias(composed, alone, x2d):
    # After the later state and bias are removed, these compositions give the
    # columns and names of a single observable.
    obs, ref = composed(), alone()
    y = obs.fit_transform(x2d)

    assert_array_equal(y, ref.fit_transform(x2d))
    assert obs.n_output_features_ == ref.n_output_features_
    assert obs.get_feature_names() == ref.get_feature_names()
    assert_array_equal(obs.inverse(y), x2d[obs.n_consumed_samples :])


def test_concat_feature_names_describe_the_columns(x2d):
    obs = Identity() + Polynomial(degree=2)
    y = obs.fit_transform(x2d)
    a, b = x2d.T

    assert obs.get_feature_names(["a", "b"]) == ["a", "b", "1", "a^2", "a b", "b^2"]
    assert obs.n_output_features_ == 6
    assert_allclose(y, np.column_stack([a, b, np.ones_like(a), a**2, a * b, b**2]))


@pytest.mark.parametrize(
    "make_obs, n_columns",
    [
        (lambda: Identity() + Polynomial(degree=2), 6),
        (lambda: Polynomial(degree=2) + Identity(), 6),
        (lambda: Polynomial(degree=2) + TimeDelay(delay=2, n_delays=2), 10),
        (
            lambda: RandomFourierFeatures(
                include_state=False, gamma=0.1, D=2, random_state=0
            )
            + Identity()
            + Polynomial(degree=2),
            10,
        ),
        (tutorial_composition, 22),
    ],
    ids=[
        "identity+poly2",
        "poly2+identity",
        "poly2+delay",
        "rff_no_state+identity+poly2",
        "tutorial",
    ],
)
def test_concat_keeps_each_state_coordinate_once(make_obs, n_columns, x2d):
    obs = make_obs()
    y = obs.fit_transform(x2d)
    states = x2d[obs.n_consumed_samples :]

    assert y.shape[1] == obs.n_output_features_ == n_columns
    assert len(obs.get_feature_names()) == n_columns
    for i in range(states.shape[1]):
        copies = [j for j in range(y.shape[1]) if np.allclose(y[:, j], states[:, i])]
        assert len(copies) == 1
    assert sum(np.allclose(y[:, j], 1.0) for j in range(y.shape[1])) <= 1
    assert_allclose(obs.inverse(y), states)


def test_tutorial_composition_names_match_its_columns(x2d):
    obs = tutorial_composition()
    y = obs.fit_transform(x2d)
    names = obs.get_feature_names(["x1", "x2"])
    x1, x2 = x2d[10:].T  # TimeDelay(delay=5, n_delays=2) consumes 10 samples

    assert names == [
        "1",
        "x1",
        "x2",
        "sin(x1)",
        "sin(x2)",
        "cos(x1)",
        "cos(x2)",
        "e^(x1)cos(x2)",
        "x1(t-5dt)",
        "x2(t-5dt)",
        "x1(t-10dt)",
        "x2(t-10dt)",
    ] + [f"{f}(w_{i}'x)/sqrt(2)" for f in ("cos", "sin") for i in range(2)] + [
        f"{f}(w_{i}'x)/sqrt(3)" for f in ("cos", "sin") for i in range(3)
    ]
    assert_allclose(
        y[:, :8],
        np.column_stack(
            [
                np.ones_like(x1),
                x1,
                x2,
                np.sin(x1),
                np.sin(x2),
                np.cos(x1),
                np.cos(x2),
                np.exp(x1) * np.cos(x2),
            ]
        ),
    )
    assert_allclose(y[:, 8:10], x2d[5:45])
    assert_allclose(y[:, 10:12], x2d[:40])


def test_identity_plus_polynomial_with_mpedmd_on_a_rotation():
    # MPEDMD rejects a dictionary with linearly dependent columns, so the
    # repeated state made it raise. Over full periods of a rotation the linear
    # and quadratic monomials are an invariant dictionary, and the
    # measure-preserving model reproduces the trajectory.
    theta = 2 * np.pi / 20
    a = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    x = np.empty((41, 2))
    x[0] = [1.0, 0.5]
    for i in range(40):
        x[i + 1] = a @ x[i]

    model = pk.Koopman(
        observables=Identity() + Polynomial(degree=2, include_bias=False),
        regressor=pk.regression.MPEDMD(),
    ).fit(x)

    assert model.observables.n_output_features_ == 5
    assert_allclose(model.simulate(x[0], n_steps=10), x[1:11], atol=1e-10)


def test_identity_plus_polynomial_with_default_edmd_is_stable():
    # Exact data from a stable linear map. The degree-2 polynomials are an
    # invariant dictionary, so EDMD() must recover |lambda| <= 1 and the data.
    rng = np.random.default_rng(9)
    r, th = rng.uniform(0.6, 0.97), rng.uniform(0.1, 1.0)
    q = rng.standard_normal((2, 2))
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    a = q @ (r * rot) @ np.linalg.inv(q)
    x = np.zeros((161, 2))
    x[0] = rng.uniform(-1, 1, 2)
    for k in range(160):
        x[k + 1] = a @ x[k]

    model = pk.Koopman(
        observables=Identity() + Polynomial(degree=2), regressor=pk.regression.EDMD()
    ).fit(x[:120])

    # The data decay fast, so the least squares are ill-conditioned and the
    # simulate error is about 3e-5 here; before the fix it was about 4e41.
    assert np.abs(model.lamda_array).max() < 1 + 1e-6
    assert_allclose(model.simulate(x[0], n_steps=30), x[1:31], atol=1e-3)
