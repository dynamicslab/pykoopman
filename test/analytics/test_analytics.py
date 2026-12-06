"""Test for pykoopman.analytics"""
from __future__ import annotations

import numpy as np
import pykoopman as pk
import pytest
from pykoopman.analytics import ModesSelectionPAD21
from pykoopman.common import Linear2Ddynamics


@pytest.fixture
def data_linear_dynamics():
    # Create instance of the dynamical system
    sys = Linear2Ddynamics()

    # Collect training data
    n_pts = 51
    n_int = 1
    xx, yy = np.meshgrid(np.linspace(-1, 1, n_pts), np.linspace(-1, 1, n_pts))
    x = np.vstack((xx.flatten(), yy.flatten()))
    n_traj = x.shape[1]

    X, Y = sys.collect_data(x, n_int, n_traj)
    return X, Y, sys


@pytest.fixture
def edmd_model(data_linear_dynamics):
    # a vanilla model with polynomial features (10 modes)
    X, Y, _ = data_linear_dynamics
    regressor = pk.regression.EDMD()
    obsv = pk.observables.Polynomial(degree=3)
    model = pk.Koopman(observables=obsv, regressor=regressor)
    model.fit(X.T, y=Y.T)
    return model


@pytest.fixture
def validate_data_traj(data_linear_dynamics):
    # three validation trajectories of different lengths, as in the tutorial
    _, _, sys = data_linear_dynamics
    Xval = []
    for x0, n_int_val in (
        ([[-0.3], [-0.3]], 41),
        ([[-0.923], [0.59]], 17),
        ([[-2.5], [1.99]], 23),
    ):
        xval = np.array(x0)
        xval_list = []
        for i in range(n_int_val):
            xval_list.append(xval)
            xval = sys.linear_map(xval)
        Xval.append(np.hstack(xval_list).T)
    # assemble them as a dictionary
    return [{"t": np.arange(tmp.shape[0]), "x": tmp} for tmp in Xval]


def _printed_rows(text):
    """Cells of the rows of the tables in `text`, without the header rows."""
    return [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith("|") and "Index" not in line
    ]


def test_sparse_selection(data_linear_dynamics, edmd_model, validate_data_traj):
    X, _, _ = data_linear_dynamics

    # perform analysis -- just to check if everything is running
    analysis = ModesSelectionPAD21(
        edmd_model, validate_data_traj, truncation_threshold=1e-3, plot=False
    )
    analysis.sweep_among_best_L_modes(
        L=6, ALPHA_RANGE=np.logspace(-7, 1, 10), save_figure=False, plot=False
    )
    analysis.prune_model(i_alpha=6, x_train=X.T)


def test_qr_table_prints_the_q_of_each_listed_mode(
    edmd_model, validate_data_traj, capsys
):
    analysis = ModesSelectionPAD21(edmd_model, validate_data_traj, plot=False)
    rows = _printed_rows(capsys.readouterr().out)
    index = [int(row[0]) for row in rows]
    q = [float(row[2]) for row in rows]

    # the rows list the modes from the smallest to the largest Q ...
    np.testing.assert_array_equal(
        index, analysis.small_to_large_error_eigen_index[: len(rows)]
    )
    # ... so the Q printed next to them can only grow from row to row
    assert q == sorted(q)


def test_sweep_table_prints_the_alpha_of_each_row(
    edmd_model, validate_data_traj, capsys
):
    analysis = ModesSelectionPAD21(edmd_model, validate_data_traj, plot=False)
    capsys.readouterr()

    # in ascending order: an alpha too small to drop every mode, and one so large
    # that it does
    analysis.sweep_among_best_L_modes(
        L=6, ALPHA_RANGE=np.array([1e-10, 1e6]), save_figure=False, plot=False
    )
    rows = {float(row[1]): row for row in _printed_rows(capsys.readouterr().out)}

    assert sorted(rows) == [1e-10, 1e6]
    # alpha = 1e6: no mode is kept, so nothing is reconstructed
    assert int(rows[1e6][2]) == 0
    assert float(rows[1e6][3]) == pytest.approx(1.0)
    # alpha = 1e-10: modes are kept, and they reconstruct part of the state
    assert int(rows[1e-10][2]) > 0
    assert float(rows[1e-10][3]) < 1.0
