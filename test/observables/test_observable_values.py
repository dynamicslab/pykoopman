"""Tests of the values and the names of observables against closed forms."""
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from pykoopman.observables import CustomObservables
from pykoopman.observables import Identity
from pykoopman.observables import Polynomial
from pykoopman.observables import RadialBasisFunction
from pykoopman.observables import RandomFourierFeatures
from pykoopman.observables import TimeDelay
from scipy.special import xlogy
from sklearn.metrics.pairwise import rbf_kernel

# The documentation of the class only names these functions of the distance r to a
# center. These are their usual definitions, with kernel_width as the shape
# parameter e. xlogy(r**2, r) is r**2 * log(r), continued by its limit 0 at r = 0.
RADIAL_FUNCTIONS = {
    "gauss": lambda r, e: np.exp(-((e * r) ** 2)),
    "invquad": lambda r, e: 1 / (1 + (e * r) ** 2),
    "invmultquad": lambda r, e: 1 / np.sqrt(1 + (e * r) ** 2),
    "thinplate": lambda r, e: xlogy(r**2, r),
}


@pytest.mark.parametrize("rbf_type", RADIAL_FUNCTIONS)
def test_radial_basis_functions_match_their_closed_forms(rbf_type):
    # centers has one column per center. r holds the distances between the states (its
    # rows) and the centers (its columns), sides of triangles 3, 4, 5 and 6, 8, 10.
    x = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, 4.0]])
    centers = np.array([[0.0, 3.0, 0.0], [0.0, 4.0, 8.0]])
    r = np.array([[0, 5, 8], [6, 5, 10], [5, 0, 5]])
    obs = RadialBasisFunction(rbf_type, n_centers=3, centers=centers, kernel_width=0.2)

    # On a center, thinplate is evaluated as 0 * log(0) before it is set to 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        y = obs.fit_transform(x)

    assert_allclose(y, np.hstack([x, RADIAL_FUNCTIONS[rbf_type](r, 0.2)]), rtol=1e-12)
    basis_names = ["phi(x(t)-c0)", "phi(x(t)-c1)", "phi(x(t)-c2)"]
    assert obs.get_feature_names(["a", "b"]) == ["a(t)", "b(t)"] + basis_names
    assert obs.get_feature_names() == ["x0(t)", "x1(t)"] + basis_names


@pytest.mark.filterwarnings("ignore:`rcond` parameter will change:FutureWarning")
def test_radial_basis_functions_without_the_state_have_one_name_per_center():
    obs = RadialBasisFunction(n_centers=3, centers=np.eye(2, 3), include_state=False)
    obs.fit(np.eye(2))

    assert obs.get_feature_names() == ["phi(x(t)-c0)", "phi(x(t)-c1)", "phi(x(t)-c2)"]
    assert obs.size == 3


def test_default_centers_cover_the_range_of_each_state():
    x = np.random.default_rng(0).uniform([5, -30], [6, -10], (50, 2))
    state = np.random.get_state()  # fit draws from the global generator
    obs = RadialBasisFunction(n_centers=20).fit(x)
    np.random.set_state(state)

    assert_allclose(obs.centers.min(axis=1), x.min(axis=0), rtol=1e-12)
    assert_allclose(obs.centers.max(axis=1), x.max(axis=0), rtol=1e-12)


def test_random_fourier_features_approximate_the_gaussian_kernel():
    # The inner product of the features of x and y estimates the Gaussian kernel
    # k = exp(-gamma |x - y|**2) with the standard error (1 - k**2) / sqrt(2 D), here
    # at most 0.0023. Half or twice the right gamma would change some k by 0.24.
    x = np.array([[0.0, 0.0], [0.2, 0.1], [0.5, 0.0], [0.3, -0.4], [-0.6, 0.5]])
    obs = RandomFourierFeatures(gamma=3.0, D=100_000, random_state=0)

    z = obs.fit_transform(x)[:, 2:]

    assert_allclose(z @ z.T, rbf_kernel(x, gamma=3.0), atol=0.02)


def test_random_fourier_feature_names_describe_the_columns():
    x = np.random.default_rng(0).uniform(-1, 1, (6, 2))
    obs = RandomFourierFeatures(D=2, random_state=0)
    y = obs.fit_transform(x)
    angle_0, angle_1 = (x @ obs.w).T
    expected = {
        "a": x[:, 0],
        "b": x[:, 1],
        "cos(w_0'x)/sqrt(2)": np.cos(angle_0) / np.sqrt(2),
        "cos(w_1'x)/sqrt(2)": np.cos(angle_1) / np.sqrt(2),
        "sin(w_0'x)/sqrt(2)": np.sin(angle_0) / np.sqrt(2),
        "sin(w_1'x)/sqrt(2)": np.sin(angle_1) / np.sqrt(2),
    }

    assert obs.get_feature_names(["a", "b"]) == list(expected)
    assert obs.get_feature_names()[:2] == ["x0", "x1"]
    assert_allclose(y.T, list(expected.values()), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "x, expected",
    [
        ([2, 3, 5], [1, 2, 3, 5, 6, 10, 15, 30]),
        ([1j, 2, 3 + 1j], [1, 1j, 2, 3 + 1j, 2j, -1 + 3j, 6 + 2j, -2 + 6j]),
    ],
    ids=["real", "complex"],
)
def test_interaction_only_polynomials_are_products_of_distinct_states(x, expected):
    obs = Polynomial(degree=3, interaction_only=True)

    y = obs.fit_transform(np.array([x]))

    assert_array_equal(y, [expected])
    names = ["1", "a", "b", "c", "a b", "a c", "b c", "a b c"]
    assert obs.get_feature_names(["a", "b", "c"]) == names


def test_custom_observables_with_self_interactions_pair_a_state_with_itself():
    # f0(s, t) = s - 10 t is evaluated at (a, a), (a, b) and (b, b).
    obs = CustomObservables(
        [lambda s, t: s - 10 * t, lambda s: -s], interaction_only=False
    )

    y = obs.fit_transform(np.array([[2.0, 3.0]]))

    assert_array_equal(y, [[2, 3, -18, -28, -27, -2, -3]])
    names = ["a", "b", "f0(a,a)", "f0(a,b)", "f0(b,b)", "f1(a)", "f1(b)"]
    assert obs.get_feature_names(["a", "b"]) == names


@pytest.mark.parametrize(
    "obs",
    [
        Identity(),
        TimeDelay(),
        CustomObservables([lambda s: s**2]),
        RadialBasisFunction(n_centers=2, centers=np.eye(2)),
        RandomFourierFeatures(D=1, random_state=0),
    ],
    ids=["identity", "delay", "custom", "radial", "fourier"],
)
def test_feature_names_need_one_input_name_per_state(obs):
    obs.fit(np.eye(2))

    with pytest.raises(ValueError, match=r"\(2\) elements"):
        obs.get_feature_names(["a"])
