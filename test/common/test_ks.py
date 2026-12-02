from __future__ import annotations

from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from mpl_toolkits.mplot3d import Axes3D
from pykoopman.common import ks


@pytest.fixture
def ks_model():
    n = 64
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dt = 0.01
    nu = 0.1
    return ks(n, x, nu, dt)


@pytest.fixture
def clean_figures():
    # Other plotting tests leave their figures open. Start from none, so that
    # plt.get_fignums() lists only the figures of the helper under test, and
    # close those afterwards.
    plt.close("all")
    yield
    plt.close("all")


def test_ks_init(ks_model):
    assert ks_model.n_states == 64
    assert ks_model.dt == 0.01
    assert ks_model.E.shape == (64,)


def test_ks_sys_not_implemented(ks_model):
    with pytest.raises(NotImplementedError):
        ks_model.sys(0, np.zeros(64), 0)


def test_ks_simulate(ks_model):
    x0 = np.sin(ks_model.x)
    n_int = 10
    n_sample = 2
    X, t = ks_model.simulate(x0, n_int, n_sample)

    expected_steps = n_int // n_sample
    assert X.shape == (expected_steps, ks_model.n_states)
    assert len(t) == expected_steps


def test_ks_collect_data_continuous_not_implemented(ks_model):
    with pytest.raises(NotImplementedError):
        ks_model.collect_data_continuous(np.zeros((1, 64)))


def test_ks_collect_one_step_data_discrete(ks_model):
    n_traj = 3
    x0_single = np.sin(ks_model.x)
    x0 = np.vstack([x0_single] * n_traj)

    X, Y = ks_model.collect_one_step_data_discrete(x0)

    assert X.shape == (n_traj, ks_model.n_states)
    assert Y.shape == (n_traj, ks_model.n_states)


def test_ks_collect_one_trajectory_data(ks_model):
    x0 = np.sin(ks_model.x)
    n_int = 10
    n_sample = 2
    y = ks_model.collect_one_trajectory_data(x0, n_int, n_sample)

    expected_steps = n_int // n_sample
    assert y.shape == (expected_steps, ks_model.n_states)


@patch("matplotlib.pyplot.show")
def test_ks_visualize_data(mock_show, ks_model, clean_figures):
    n_snapshots = 5
    X, t = ks_model.simulate(np.sin(ks_model.x), n_int=20, n_sample=4)

    ks_model.visualize_data(ks_model.x, t, X)

    mock_show.assert_called_once()
    assert len(plt.get_fignums()) == 1
    (ax,) = plt.gcf().axes
    assert isinstance(ax, Axes3D)
    assert ax.get_xlabel() == r"$x$"
    assert ax.get_zlabel() == r"time $t$"
    # One curve of u over x for each snapshot, placed at its time.
    assert len(ax.lines) == n_snapshots
    for i, line in enumerate(ax.lines):
        xs, ys, zs = line.get_data_3d()
        np.testing.assert_allclose(xs, ks_model.x)
        np.testing.assert_allclose(ys, X[i])
        np.testing.assert_allclose(zs, t[i])


@patch("matplotlib.pyplot.show")
def test_ks_visualize_state_space(mock_show, ks_model, clean_figures):
    X = np.random.default_rng(0).random((10, ks_model.n_states))
    u, s, _ = np.linalg.svd(X, full_matrices=False)

    ks_model.visualize_state_space(X)

    # One figure for the singular values, then one for the trajectory along
    # the leading three principal components.
    assert mock_show.call_count == 2
    spectrum, pca = (plt.figure(n).axes for n in plt.get_fignums())
    (ax,) = spectrum
    assert ax.get_yscale() == "log"
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_ydata(), s)
    (ax,) = pca
    assert isinstance(ax, Axes3D)
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_data_3d(), u[:, :3].T)


@pytest.mark.parametrize("n_snapshots", [1, 2])
def test_ks_visualize_state_space_few_snapshots(n_snapshots, ks_model, clean_figures):
    # Fewer than three snapshots have fewer than three principal components.
    # The components that the data lacks are drawn as zero.
    x0 = np.sin(ks_model.x)
    X, _ = ks_model.simulate(x0, n_int=2 * n_snapshots, n_sample=2)
    assert X.shape == (n_snapshots, ks_model.n_states)
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    pcs = np.zeros((n_snapshots, 3))
    pcs[:, :n_snapshots] = u

    with patch("matplotlib.pyplot.show") as mock_show:
        ks_model.visualize_state_space(X)

    assert mock_show.call_count == 2
    spectrum, pca = (plt.figure(n).axes for n in plt.get_fignums())
    (ax,) = spectrum
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_ydata(), s)
    (ax,) = pca
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_data_3d(), pcs.T)
