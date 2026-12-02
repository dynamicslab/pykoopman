from __future__ import annotations

from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from pykoopman.common import vbe


@pytest.fixture
def vbe_model():
    n = 64
    x = np.linspace(-10, 10, n, endpoint=False)
    dt = 0.01
    return vbe(n, x, dt)


@pytest.fixture
def clean_figures():
    # Other plotting tests leave their figures open. Start from none, so that
    # plt.get_fignums() lists only the figures of the helper under test, and
    # close those afterwards.
    plt.close("all")
    yield
    plt.close("all")


def test_vbe_init(vbe_model):
    assert vbe_model.n_states == 64
    assert vbe_model.dt == 0.01


def test_vbe_sys(vbe_model):
    t = 0
    x = np.zeros(vbe_model.n_states)
    u = 0
    dx = vbe_model.sys(t, x, u)
    assert dx.shape == (vbe_model.n_states,)
    assert np.all(dx == 0)


def test_vbe_simulate(vbe_model):
    x0 = np.exp(-(vbe_model.x**2))
    n_int = 10
    n_sample = 2
    X, t = vbe_model.simulate(x0, n_int, n_sample)

    expected_steps = n_int // n_sample
    assert X.shape == (expected_steps, vbe_model.n_states)
    assert len(t) == expected_steps


def test_vbe_collect_data_continuous(vbe_model):
    n_traj = 3
    x0_single = np.exp(-(vbe_model.x**2))
    x0 = np.vstack([x0_single] * n_traj)

    X, Y = vbe_model.collect_data_continuous(x0)

    assert X.shape == (n_traj, vbe_model.n_states)
    assert Y.shape == (n_traj, vbe_model.n_states)


def test_vbe_collect_one_step_data_discrete(vbe_model):
    n_traj = 3
    x0_single = np.exp(-(vbe_model.x**2))
    x0 = np.vstack([x0_single] * n_traj)

    X, Y = vbe_model.collect_one_step_data_discrete(x0)

    assert X.shape == (n_traj, vbe_model.n_states)
    assert Y.shape == (n_traj, vbe_model.n_states)


def test_vbe_collect_one_trajectory_data(vbe_model):
    x0 = np.exp(-(vbe_model.x**2))
    n_int = 10
    n_sample = 2
    y = vbe_model.collect_one_trajectory_data(x0, n_int, n_sample)

    expected_steps = n_int // n_sample
    assert y.shape == (expected_steps, vbe_model.n_states)


@patch("matplotlib.pyplot.show")
def test_vbe_visualize_data(mock_show, vbe_model):
    x0 = np.exp(-(vbe_model.x**2))
    n_int = 10
    n_sample = 5
    X, t = vbe_model.simulate(x0, n_int, n_sample)

    vbe_model.visualize_data(vbe_model.x, t, X)
    mock_show.assert_called()


@patch("matplotlib.pyplot.show")
def test_vbe_visualize_state_space(mock_show, vbe_model):
    X = np.random.rand(10, vbe_model.n_states)
    vbe_model.visualize_state_space(X)
    mock_show.assert_called()


@pytest.mark.parametrize("n_snapshots", [1, 2])
def test_vbe_visualize_state_space_few_snapshots(n_snapshots, vbe_model, clean_figures):
    # Fewer than three snapshots have fewer than three principal components.
    # The components that the data lacks are drawn as zero.
    x0 = np.exp(-(vbe_model.x**2))
    X, _ = vbe_model.simulate(x0, n_int=2 * n_snapshots, n_sample=2)
    assert X.shape == (n_snapshots, vbe_model.n_states)
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    pcs = np.zeros((n_snapshots, 3))
    pcs[:, :n_snapshots] = u

    with patch("matplotlib.pyplot.show") as mock_show:
        vbe_model.visualize_state_space(X)

    assert mock_show.call_count == 2
    spectrum, pca = (plt.figure(n).axes for n in plt.get_fignums())
    (ax,) = spectrum
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_ydata(), s)
    (ax,) = pca
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_data_3d(), pcs.T)
