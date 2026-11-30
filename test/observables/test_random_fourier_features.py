"""Tests for the random frequencies drawn by RandomFourierFeatures."""
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from pykoopman.observables import RandomFourierFeatures


@pytest.fixture
def restore_global_rng():
    """Leave numpy's global generator as the test found it."""
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.mark.usefixtures("restore_global_rng")
@pytest.mark.parametrize("random_state", [None, 7])
def test_fit_keeps_global_numpy_seed(random_state):
    # fit must draw from a generator of its own. A seed the caller set on
    # numpy's global generator then still decides the caller's next draws.
    x = np.array([[0.5, -1.0], [1.5, 2.0]])
    np.random.seed(0)
    expected = np.random.rand(5)

    np.random.seed(0)
    RandomFourierFeatures(random_state=random_state).fit(x)

    assert_array_equal(np.random.rand(5), expected)


def test_integer_random_state_reproduces_earlier_features():
    # An integer seed must keep giving the features of earlier releases, whose
    # frequencies were np.random.seed(1) followed by np.random.normal(0, 1,
    # (2, 2)). With gamma=0.5 the scale sqrt(2 * gamma) is exactly 1.
    x = np.array([[0.5, -1.0], [1.5, 2.0]])
    obs = RandomFourierFeatures(gamma=0.5, D=2, random_state=1).fit(x)

    assert_allclose(
        obs.w,
        [
            [1.6243453636632417, -0.6117564136500754],
            [-0.5281717522634557, -1.0729686221561705],
        ],
        rtol=1e-12,
    )
    assert_allclose(
        obs.transform(x),
        [
            [
                0.5,
                -1.0,
                0.16151555822699132,
                0.5090695716161192,
                0.6884131931119735,
                0.4907628462450889,
            ],
            [
                1.5,
                2.0,
                0.13397513627752947,
                -0.7049557071210979,
                0.6942986841838441,
                -0.05511307465014833,
            ],
        ],
        rtol=1e-12,
    )
