"""Tests for pykoopman.regression objects and methods."""
from __future__ import annotations

import numpy as np
import pykoopman as pk
import pytest
import torch
from pydmd import DMD
from pykoopman.regression import BaseRegressor
from pykoopman.regression import EDMD
from pykoopman.regression import KDMD
from pykoopman.regression import NNDMD
from pykoopman.regression import PyDMDRegressor
from pykoopman.regression._nndmd import DissipativeKoopmanOperator
from sklearn.gaussian_process.kernels import RBF


class RegressorWithoutFit:
    def __init__(self):
        pass

    def predict(self, x):
        return x


class RegressorWithoutPredict:
    def __init__(self):
        pass

    def fit(self, x):
        return self


@pytest.mark.parametrize(
    "regressor", [RegressorWithoutFit(), RegressorWithoutPredict()]
)
def test_bad_regressor_input(regressor):
    """test if BaseRegressor is going to raise TypeError for wrong input"""
    with pytest.raises(TypeError):
        BaseRegressor(regressor)


@pytest.mark.parametrize(
    "data_xy",
    [
        # case 1,2 only work for pykoopman class
        # case 1: single step single traj, no validation
        (np.random.rand(200, 3), None),
        # case 2: single step multiple traj, no validation
        (np.random.rand(200, 3), np.random.rand(200, 3)),
    ],
)
@pytest.mark.parametrize(
    "regressor",
    [
        EDMD(svd_rank=10),
        PyDMDRegressor(DMD(svd_rank=10)),
        KDMD(svd_rank=10, kernel=RBF(length_scale=1)),
    ],
)
def test_fit_regressors(data_xy, regressor):
    """test if using nndmd regressor alone will run the fit without error

    Note:
        `pydmd.DMD` cannot be used to fit nonconsecutive data
    """
    x, y = data_xy
    regressor.fit(x, y)


@pytest.mark.parametrize(
    "data_xy",
    [
        # case 1,2 only work for pykoopman class
        # case 1: single step single traj, no validation
        (np.random.rand(200, 3), None),
        # case 2: single step multiple traj, no validation
        (
            np.random.rand(200, 3),
            np.random.rand(200, 3)  # because "x" is not a list, so we think this
            # is single step
        ),
        # case 3,4 works for regressor directly
        # case 3: multiple traj, no validation
        (
            [np.random.rand(200, 3), np.random.rand(100, 3)],  # this is training
            None,  # no validation
        ),
        # case 4: multiple traj, with validation
        (
            [np.random.rand(100, 3), np.random.rand(100, 3)],  # this is training
            [np.random.rand(300, 3), np.random.rand(400, 3)],  # this is validation
        ),
    ],
)
@pytest.mark.parametrize(
    "regressor",
    [
        NNDMD(
            mode="Dissipative",
            look_forward=2,
            config_encoder=dict(
                input_size=3, hidden_sizes=[32] * 2, output_size=4, activations="swish"
            ),
            config_decoder=dict(
                input_size=4, hidden_sizes=[32] * 2, output_size=3, activations="linear"
            ),
            batch_size=512,
            lbfgs=True,
            normalize=False,
            normalize_mode="max",
            trainer_kwargs=dict(max_epochs=1, accelerator="cpu"),
        )
    ],
)
def test_fit_nndmd_regressor(data_xy, regressor):
    """test if using nndmd regressor alone will run the fit without error"""
    x, y = data_xy
    regressor.fit(x, y)


@pytest.mark.parametrize(
    "data_xy",
    [
        # # case 1,2 only work for pykoopman class
        # # case 1: single step single traj, no validation
        # (
        #         np.random.rand(200, 3),
        #         None
        # ),
        # # case 2: single step multiple traj, no validation
        # (
        #         np.random.rand(200, 3),
        #         np.random.rand(200, 3) # because "x" is not a list, so we think this
        #                                # is single step
        # ),
        # # case 3,4 works for regressor directly
        # # case 3: multiple traj, no validation
        # (
        #         [np.random.rand(200, 3), np.random.rand(100, 3)],  # this is training
        #         None  # no validation
        # ),
        # case 4: multiple traj, with validation
        (
            [np.random.rand(100, 3), np.random.rand(100, 3)],  # this is training
            [np.random.rand(300, 3), np.random.rand(400, 3)],  # this is validation
        ),
    ],
)
@pytest.mark.parametrize(
    "regressor",
    [
        NNDMD(
            mode="Dissipative",
            look_forward=2,
            config_encoder=dict(
                input_size=3, hidden_sizes=[32] * 2, output_size=4, activations="swish"
            ),
            config_decoder=dict(
                input_size=4, hidden_sizes=[32] * 2, output_size=3, activations="linear"
            ),
            batch_size=512,
            lbfgs=True,
            normalize=False,
            normalize_mode="max",
            trainer_kwargs=dict(max_epochs=1, accelerator="cpu"),
        )
    ],
)
def test_fit_dlkoopman(data_xy, regressor):
    """test if using NNDMD regressor work inside pykoopman"""
    model_d = pk.Koopman(regressor=regressor)
    model_d.fit(data_xy[0], data_xy[1], dt=1)


@pytest.fixture
def torch_seed():
    """seed the global torch generator, and restore its state after the test

    NNDMD and its operators draw their initial values from the global generator.
    The state is restored so that the tests which use this fixture do not change
    the random numbers that any other test gets.
    """
    state = torch.get_rng_state()
    torch.manual_seed(0)
    yield
    torch.set_rng_state(state)


@pytest.mark.usefixtures("torch_seed")
@pytest.mark.parametrize(
    "diagonal",
    [
        pytest.param([0.3, -0.2, 0.05, 1.0], id="mixed"),
        pytest.param([1.0, 1.0, 1.0, 1.0], id="positive"),
    ],
)
def test_dissipative_operator_is_dissipative_for_any_parameters(diagonal):
    """test if the Dissipative operator stays dissipative for any parameter values

    Training can move the parameters away from their initial values. K is
    dissipative when its symmetric part (K + K^T) / 2 is negative semidefinite,
    and then exp(dt K) does not expand any vector.
    """
    operator = DissipativeKoopmanOperator(dim=4, dt=0.5, init_std=0.1)
    with torch.no_grad():
        operator.diagonal.copy_(torch.tensor(diagonal))
        operator.off_diagonal.normal_()
        K = operator.get_K()
        K_discrete = operator.get_discrete_time_Koopman_Operator()
    assert torch.linalg.eigvalsh((K + K.T) / 2).max().item() <= 1e-6
    assert torch.linalg.matrix_norm(K_discrete, ord=2).item() <= 1 + 1e-6


@pytest.mark.usefixtures("torch_seed")
def test_dissipative_operator_keeps_nonpositive_diagonal():
    """test if a nonpositive diagonal enters K unchanged

    An operator saved by an earlier release whose diagonal stayed nonpositive
    then gives the same K when it is loaded.
    """
    operator = DissipativeKoopmanOperator(dim=3, dt=1.0, init_std=0.1)
    with torch.no_grad():
        operator.diagonal.copy_(torch.tensor([-0.5, -0.01, 0.0]))
        operator.off_diagonal.copy_(
            torch.tensor([[7.0, 1.0, 2.0], [3.0, 8.0, 4.0], [5.0, 6.0, 9.0]])
        )
        K = operator.get_K()
    expected = torch.tensor([[-0.5, -2.0, -3.0], [2.0, -0.01, -2.0], [3.0, 2.0, 0.0]])
    torch.testing.assert_close(K, expected)


@pytest.mark.usefixtures("torch_seed")
def test_dissipative_operator_learns_decay_from_zero_diagonal():
    """test if a diagonal that is exactly zero can still learn decay

    A zero diagonal arises, for example, when a Dissipative operator is started
    from a Hamiltonian one. The data decay by 10 percent per step, so the
    diagonal of K has to move from 0 to ln(0.9), about -0.105.
    """
    operator = DissipativeKoopmanOperator(dim=2, dt=1.0, init_std=0.1)
    with torch.no_grad():
        operator.diagonal.zero_()
    angle = 0.3
    A = 0.9 * np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    x = torch.randn(64, 2)
    y = x @ torch.tensor(A.T, dtype=torch.float32)
    optimizer = torch.optim.Adam(operator.parameters(), lr=1e-2)
    for _ in range(300):
        optimizer.zero_grad()
        loss = torch.mean((operator(x) - y) ** 2)
        loss.backward()
        optimizer.step()
    assert operator.get_K().diagonal().max().item() < -0.05


def _fit_growing_rotation(lbfgs, batch_size, max_epochs, diagonal=None):
    """fit NNDMD with mode="Dissipative" to a rotation that grows by 5 percent

    If diagonal is given, the stored diagonal of the operator is set to these
    values before the fit.
    """
    growth, angle = 1.05, 0.3
    A = growth * np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    grid = np.linspace(-1, 1, 21)
    xx, yy = np.meshgrid(grid, grid)
    x = np.column_stack([xx.ravel(), yy.ravel()])
    y = x @ A.T
    regressor = NNDMD(
        mode="Dissipative",
        dt=1.0,
        look_forward=1,
        config_encoder=dict(
            input_size=2, hidden_sizes=[16], output_size=2, activations="linear"
        ),
        config_decoder=dict(
            input_size=2, hidden_sizes=[16], output_size=2, activations="linear"
        ),
        batch_size=batch_size,
        lbfgs=lbfgs,
        normalize=False,
        trainer_kwargs=dict(
            max_epochs=max_epochs,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            logger=False,
        ),
    )
    if diagonal is not None:
        operator = regressor._regressor._koopman_propagator
        with torch.no_grad():
            operator.diagonal.copy_(torch.tensor(diagonal))
    model = pk.Koopman(regressor=regressor)
    model.fit(x, y)
    return model, regressor


@pytest.mark.usefixtures("torch_seed")
@pytest.mark.parametrize(
    "lbfgs, batch_size, max_epochs",
    [
        pytest.param(False, 64, 10, id="adam"),
        pytest.param(True, 512, 3, id="lbfgs"),
    ],
)
def test_dissipative_nndmd_stays_stable_on_growing_data(lbfgs, batch_size, max_epochs):
    """test if NNDMD with mode="Dissipative" stays stable on growing data

    The data come from a rotation that grows by 5 percent per step, so a fit
    without the constraint would have eigenvalues of modulus 1.05. A dissipative
    model cannot have eigenvalues outside the unit circle.
    """
    model, _ = _fit_growing_rotation(lbfgs, batch_size, max_epochs)
    assert np.abs(np.diag(model.lamda)).max() <= 1 + 1e-5


@pytest.mark.usefixtures("torch_seed")
def test_dissipative_nndmd_stores_the_diagonal_of_k():
    """test if fit stores the diagonal that enters K

    The fit starts from a stored diagonal of [+0.5, -0.5], which K uses as
    [-0.5, -0.5]. One epoch of Adam takes seven steps of about 1e-3, so the
    first entry is still positive when training ends. fit has to turn it into
    about -0.5 and to leave the second entry as it is. pykoopman 1.2.4 and
    earlier build K from the stored parameter directly, and a positive entry
    would give them a K that is not dissipative.
    """
    _, regressor = _fit_growing_rotation(
        lbfgs=False, batch_size=64, max_epochs=1, diagonal=[0.5, -0.5]
    )
    operator = regressor._regressor._koopman_propagator
    with torch.no_grad():
        K_up_to_1_2_4 = (
            torch.diag(operator.diagonal)
            + operator.off_diagonal
            - operator.off_diagonal.t()
        )
        K = operator.get_K()
    assert torch.equal(K_up_to_1_2_4, K), operator.diagonal
    torch.testing.assert_close(
        operator.diagonal.detach(), torch.tensor([-0.5, -0.5]), rtol=0, atol=0.05
    )
