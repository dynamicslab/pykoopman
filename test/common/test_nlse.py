from __future__ import annotations

from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from mpl_toolkits.mplot3d import Axes3D
from pykoopman.common import nlse

N_STATES = 64
LENGTH = 30.0


@pytest.fixture
def nlse_model():
    return nlse(N_STATES, dt=0.01, L=LENGTH)


@pytest.fixture
def grid():
    return np.linspace(-LENGTH / 2, LENGTH / 2, N_STATES, endpoint=False)


@pytest.fixture
def soliton(grid):
    return 2.0 / np.cosh(grid)


@pytest.fixture
def clean_figures():
    # Other plotting tests leave their figures open. Start from none, so that
    # plt.get_fignums() lists only the figures of the helper under test, and
    # close those afterwards.
    plt.close("all")
    yield
    plt.close("all")


def test_nlse_init(nlse_model):
    assert nlse_model.n_states == N_STATES
    assert nlse_model.dt == 0.01
    assert nlse_model.k.shape == (N_STATES,)


def test_nlse_sys(nlse_model):
    dx = nlse_model.sys(0, np.zeros(N_STATES, dtype=complex), 0)
    assert dx.shape == (N_STATES,)
    assert np.all(dx == 0)  # Should be zero for zero state


def test_nlse_simulate(nlse_model, soliton):
    n_int = 10
    n_sample = 2
    X, t = nlse_model.simulate(soliton, n_int, n_sample)

    expected_steps = n_int // n_sample
    assert X.shape == (expected_steps, N_STATES)
    assert np.iscomplexobj(X)
    np.testing.assert_allclose(t, nlse_model.dt * n_sample * np.arange(1, 6))


def test_nlse_collect_data_continuous(nlse_model, soliton):
    n_traj = 3
    x0 = np.vstack([soliton] * n_traj)

    X, Y = nlse_model.collect_data_continuous(x0)

    assert X.shape == (n_traj, N_STATES)
    assert Y.shape == (n_traj, N_STATES)


def test_nlse_collect_one_step_data_discrete(nlse_model, soliton):
    n_traj = 3
    x0 = np.vstack([soliton] * n_traj)

    X, Y = nlse_model.collect_one_step_data_discrete(x0)

    assert X.shape == (n_traj, N_STATES)
    assert Y.shape == (n_traj, N_STATES)


def test_nlse_collect_one_trajectory_data(nlse_model, soliton):
    n_int = 10
    n_sample = 2
    y = nlse_model.collect_one_trajectory_data(soliton, n_int, n_sample)

    assert y.shape == (n_int // n_sample, N_STATES)


@patch("matplotlib.pyplot.show")
def test_nlse_visualize_data(mock_show, nlse_model, grid, soliton, clean_figures):
    n_snapshots = 5
    X, t = nlse_model.simulate(soliton, n_int=20, n_sample=4)

    nlse_model.visualize_data(grid, t, X)

    mock_show.assert_called_once()
    assert len(plt.get_fignums()) == 1
    (ax,) = plt.gcf().axes
    assert isinstance(ax, Axes3D)
    assert ax.get_xlabel() == r"$x$"
    assert ax.get_zlabel() == r"time $t$"
    # One curve of |u| over x for each snapshot, placed at its time.
    assert len(ax.lines) == n_snapshots
    for i, line in enumerate(ax.lines):
        xs, ys, zs = line.get_data_3d()
        np.testing.assert_allclose(xs, grid)
        np.testing.assert_allclose(ys, abs(X[i]))
        np.testing.assert_allclose(zs, t[i])


@patch("matplotlib.pyplot.show")
def test_nlse_visualize_state_space(mock_show, nlse_model, soliton, clean_figures):
    X, _ = nlse_model.simulate(soliton, n_int=20, n_sample=4)
    u, s, _ = np.linalg.svd(X, full_matrices=False)

    nlse_model.visualize_state_space(X)

    # One figure for the singular values, then one each for the real and the
    # imaginary part of the leading three principal components.
    assert mock_show.call_count == 3
    spectrum, real_part, imag_part = (plt.figure(n).axes for n in plt.get_fignums())

    (ax,) = spectrum
    assert ax.get_yscale() == "log"
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_ydata(), s)

    for axes, part in ((real_part, np.real), (imag_part, np.imag)):
        (ax,) = axes
        assert isinstance(ax, Axes3D)
        (line,) = ax.lines
        np.testing.assert_allclose(line.get_data_3d(), part(u[:, :3]).T)


@pytest.mark.parametrize("n_snapshots", [1, 2])
def test_nlse_visualize_state_space_few_snapshots(
    n_snapshots, nlse_model, soliton, clean_figures
):
    # Fewer than three snapshots have fewer than three principal components.
    # The components that the data lacks are drawn as zero.
    X, _ = nlse_model.simulate(soliton, n_int=2 * n_snapshots, n_sample=2)
    assert X.shape == (n_snapshots, N_STATES)
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    pcs = np.zeros((n_snapshots, 3), dtype=complex)
    pcs[:, :n_snapshots] = u

    with patch("matplotlib.pyplot.show") as mock_show:
        nlse_model.visualize_state_space(X)

    assert mock_show.call_count == 3
    spectrum, real_part, imag_part = (plt.figure(n).axes for n in plt.get_fignums())
    (ax,) = spectrum
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_ydata(), s)
    for axes, part in ((real_part, np.real), (imag_part, np.imag)):
        (ax,) = axes
        (line,) = ax.lines
        np.testing.assert_allclose(line.get_data_3d(), part(pcs).T)
