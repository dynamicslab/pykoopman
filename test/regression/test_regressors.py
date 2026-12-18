"""Tests for pykoopman.regression objects and methods."""
from __future__ import annotations

import copy
import pickle

import lightning as L
import numpy as np
import pykoopman as pk
import pytest
import torch
from lightning.pytorch.callbacks import TQDMProgressBar
from lightning.pytorch.trainer.connectors import callback_connector
from pydmd import DMD
from pykoopman.regression import BaseRegressor
from pykoopman.regression import EDMD
from pykoopman.regression import KDMD
from pykoopman.regression import NNDMD
from pykoopman.regression import PyDMDRegressor
from pykoopman.regression._nndmd import DissipativeKoopmanOperator
from sklearn.gaussian_process.kernels import DotProduct
from sklearn.gaussian_process.kernels import RBF
from sklearn.model_selection import GridSearchCV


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


def _spiral(x0, n_samples):
    """return a trajectory of a rotation that decays by 5 percent per step"""
    angle = 0.3
    A = 0.95 * np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    x = np.empty((n_samples, 2))
    x[0] = x0
    for k in range(n_samples - 1):
        x[k + 1] = A @ x[k]
    return x


def _training_spirals():
    return [_spiral([1.0, 0.0], 18), _spiral([0.0, 1.0], 18)]


def _validation_spirals():
    return [_spiral([0.7, 0.7], 30), _spiral([-0.5, 0.8], 22)]


def _small_nndmd(lbfgs, batch_size=32, max_epochs=1, **trainer_kwargs):
    """return the small NNDMD that the validation tests fit to the spirals"""
    return NNDMD(
        look_forward=2,
        config_encoder=dict(
            input_size=2, hidden_sizes=[8], output_size=3, activations="tanh"
        ),
        config_decoder=dict(
            input_size=3, hidden_sizes=[8], output_size=2, activations="linear"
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
            **trainer_kwargs,
        ),
    )


def _fit_nndmd_to_spirals(
    lbfgs, validation, batch_size=32, max_epochs=1, **trainer_kwargs
):
    """fit a small NNDMD, with or without validation trajectories

    With look_forward=2 the training spirals give 32 samples, which with the
    default batch_size is one batch and so one optimizer step per epoch, and the
    validation spirals give 48 samples, which are two batches of different size.

    The global torch generator draws the initial weights and shuffles the
    training data, so it is seeded before the model is built. Its state is
    restored afterwards, so that the tests which follow get the random numbers
    they would get without this fit.
    """
    rng_state = torch.get_rng_state()
    torch.manual_seed(0)
    try:
        regressor = _small_nndmd(lbfgs, batch_size, max_epochs, **trainer_kwargs)
        regressor.fit(
            _training_spirals(), _validation_spirals() if validation else None
        )
    finally:
        torch.set_rng_state(rng_state)
    return regressor


@pytest.mark.parametrize("lbfgs", [False, True], ids=["adam", "lbfgs"])
def test_nndmd_logs_losses_on_validation_trajectories(lbfgs):
    """test if fit evaluates the model on the validation trajectories

    When fit is given two lists of trajectories, the second one is validation
    data. Its losses are logged after the training epoch as val_rnn_loss,
    val_rec_loss and val_loss, so the logged values belong to the trained
    model. They are compared with the same losses computed here from predict,
    phi and C. With look_forward=2, each state x0 that has two successors x1
    and x2 gives one sample:

    - rnn loss: squared error of the predictions of x1 and x2 from x0
    - rec loss: squared error of decoder(encoder(x)) for x0, plus the same for
      x1 and x2
    """
    regressor = _fit_nndmd_to_spirals(lbfgs, validation=True)

    metrics = regressor.trainer.callback_metrics
    assert {"val_loss", "val_rec_loss", "val_rnn_loss"} <= set(metrics)

    def autoencode(x):
        return (regressor.C @ regressor.phi(x.T)).T

    trajectories = _validation_spirals()
    x0 = np.vstack([trajectory[:-2] for trajectory in trajectories])
    x1 = np.vstack([trajectory[1:-1] for trajectory in trajectories])
    x2 = np.vstack([trajectory[2:] for trajectory in trajectories])
    successors = np.stack([x1, x2])
    predicted = np.stack([regressor.predict(x0, n=1), regressor.predict(x0, n=2)])
    rnn_loss = np.mean((predicted - successors) ** 2)
    rec_loss = np.mean((autoencode(x0) - x0) ** 2) + np.mean(
        (np.stack([autoencode(x1), autoencode(x2)]) - successors) ** 2
    )
    assert float(metrics["val_rnn_loss"]) == pytest.approx(rnn_loss, rel=1e-4)
    assert float(metrics["val_rec_loss"]) == pytest.approx(rec_loss, rel=1e-4)
    assert float(metrics["val_loss"]) == pytest.approx(rnn_loss + rec_loss, rel=1e-4)


@pytest.mark.parametrize(
    "lbfgs, batch_size, max_epochs",
    [(False, 32, 1), (True, 32, 1), (False, 8, 3)],
    ids=["adam-one-epoch", "lbfgs-one-epoch", "adam-three-epochs"],
)
def test_nndmd_validation_trajectories_do_not_train_the_model(
    lbfgs, batch_size, max_epochs
):
    """test if validation trajectories leave the trained model as it is

    Validation only evaluates the model, so the same training data from the same
    seed have to give exactly the same encoder, Koopman matrix and decoder with
    and without validation data. Over several epochs of several batches this also
    needs the validation passes to leave the global torch generator alone, since
    that generator shuffles the training data of every epoch.

    The three-epoch case uses Adam only. With four L-BFGS steps per epoch, 25 of
    200 seeds made this fit diverge on Windows, and which seeds diverge depends
    on rounding, so a seed that passes on one platform can fail on another.
    test_nndmd_reading_validation_data_draws_no_random_numbers checks the
    validation loader itself, which both optimizers share.
    """
    with_validation = _fit_nndmd_to_spirals(lbfgs, True, batch_size, max_epochs)
    without_validation = _fit_nndmd_to_spirals(lbfgs, False, batch_size, max_epochs)

    x = _spiral([1.0, 0.0], 18)
    np.testing.assert_array_equal(with_validation.phi(x.T), without_validation.phi(x.T))
    np.testing.assert_array_equal(with_validation.A, without_validation.A)
    np.testing.assert_array_equal(with_validation.C, without_validation.C)


def test_nndmd_reading_validation_data_draws_no_random_numbers():
    """test if a pass over the validation data leaves the global torch generator

    The validation data are read in order, but a DataLoader draws a seed from the
    global torch generator whenever a pass over its data starts. That generator
    also shuffles the training data, so one draw per validation pass would change
    the order of every later training epoch.
    """
    loader = _fit_nndmd_to_spirals(lbfgs=False, validation=True).dm.val_dataloader()

    state = torch.get_rng_state()
    for _ in range(2):
        for _ in loader:
            pass
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("lbfgs", [False, True], ids=["adam", "lbfgs"])
def test_nndmd_fitted_with_validation_trajectories_can_be_pickled(lbfgs):
    """test if a fit with validation data can be pickled and predicts the same

    The fitted regressor keeps its trainer, and with it the loader of the
    validation data, so that loader must not hold anything that cannot be
    pickled, such as its own torch.Generator.
    """
    regressor = _fit_nndmd_to_spirals(lbfgs, validation=True)
    restored = pickle.loads(pickle.dumps(regressor))

    x = _spiral([1.0, 0.0], 18)
    np.testing.assert_array_equal(restored.predict(x), regressor.predict(x))


@pytest.mark.parametrize(
    "trajectory, message",
    [
        (np.random.RandomState(0).rand(20, 3), "2 columns"),
        (np.random.RandomState(0).rand(20), "2 columns"),
        (np.array([[0.3, 0.4]]), "at least 2 states"),
    ],
    ids=["three-columns", "one-dimensional", "single-state"],
)
def test_nndmd_rejects_validation_trajectories_it_cannot_evaluate(trajectory, message):
    """test if fit names a validation trajectory it cannot evaluate

    The validation data are read only after training has started. A trajectory
    whose rows do not hold the 2 states of the spirals, or with a single state
    and so nothing to predict, would make the trainer fail with a shape error
    from deep inside torch. fit has to say which trajectory is wrong, and why,
    before it trains.
    """
    validation = [_spiral([0.7, 0.7], 30), trajectory]
    with pytest.raises(ValueError, match=message):
        _small_nndmd(lbfgs=False).fit(_training_spirals(), validation)


def test_nndmd_without_validation_trajectories_does_not_try_to_validate(recwarn):
    """test if fit without validation data switches the validation loop off

    The trainer warns when it is left with a validation step but no validation
    data. fit has to tell the trainer that there is nothing to validate, so that
    this warning does not come with every fit that has no validation data.
    """
    _fit_nndmd_to_spirals(lbfgs=False, validation=False)

    messages = [str(warning.message) for warning in recwarn]
    assert not [m for m in messages if "val loop" in m or "ranks is zero" in m]


def test_nndmd_without_validation_trajectories_survives_forced_validation():
    """test if fit without validation data works when the trainer validates anyway

    trainer_kwargs can switch the validation loop back on, with limit_val_batches
    or with an option that sets it, such as fast_dev_run. The trainer then has to
    be handed an empty set of validation data, and the fit has to give the same
    model as it does with the validation loop switched off.
    """
    forced = _fit_nndmd_to_spirals(lbfgs=False, validation=False, limit_val_batches=1.0)
    plain = _fit_nndmd_to_spirals(lbfgs=False, validation=False)

    assert "val_loss" not in forced.trainer.callback_metrics
    np.testing.assert_array_equal(forced.A, plain.A)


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


def _synthetic_oscillator():
    rng = np.random.default_rng(0)
    B = rng.standard_normal((20, 6))
    B /= np.linalg.norm(B, axis=0, keepdims=True)
    dt = 0.002
    t = np.arange(200) * dt
    freqs = (4.0, 20.0, 50.0)
    amps = (1.0, 0.8, 0.6)
    C = np.vstack(
        [
            v
            for a, f in zip(amps, freqs)
            for v in (a * np.cos(2 * np.pi * f * t), a * np.sin(2 * np.pi * f * t))
        ]
    )
    true_eigs = np.array(
        [np.exp(s * 2j * np.pi * f * dt) for f in freqs for s in (1, -1)]
    )
    return (B @ C).T, true_eigs


@pytest.mark.parametrize(
    "regressor",
    [
        PyDMDRegressor(DMD(svd_rank=6, forward_backward=True)),
        KDMD(svd_rank=6, kernel=DotProduct(sigma_0=0.0), forward_backward=True),
        PyDMDRegressor(
            DMD(svd_rank=6, forward_backward=True), tikhonov_regularization=1e-12
        ),
        KDMD(
            svd_rank=6,
            kernel=DotProduct(sigma_0=0.0),
            forward_backward=True,
            tikhonov_regularization=1e-12,
        ),
    ],
)
def test_forward_backward_basis_consistency(regressor):
    """Forward-backward DMD must recover exact eigenvalues on noise-free data."""
    x, true_eigs = _synthetic_oscillator()
    eigs = regressor.fit(x).eigenvalues_
    for lam in true_eigs:
        assert np.min(np.abs(eigs - lam)) < 1e-10


def test_kdmd_forward_backward_regularization_is_consistent():
    """test if the regularized forward and backward KDMD fits agree on y = x

    With identical input and output data, the forward and the backward fit
    solve the same regularized problem, so the operator is the identity. The
    forward operator has a condition number of about 3 here, so rounding errors
    stay near 1e-15. A backward fit without the regularization gives 0.49.
    """
    x, _ = _synthetic_oscillator()
    regressor = KDMD(
        svd_rank=6,
        kernel=DotProduct(sigma_0=0.0),
        forward_backward=True,
        tikhonov_regularization=1.0,
    )
    regressor.fit(x, x)
    np.testing.assert_allclose(regressor.state_matrix_, np.eye(6), rtol=0, atol=1e-12)


@pytest.mark.parametrize("normalize", [False, True], ids=["raw", "normalized"])
def test_nndmd_include_state_keeps_state_in_observables(normalize):
    """test if include_state=True makes the state the first observables

    The encoder then returns the state it is given in its first input_size
    outputs and learns the other output_size - input_size. With normalize=True
    it is given the state divided by normalize_std_factor (2 by default) times
    the standard deviation of the training data.
    """
    t = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    x = np.stack((np.cos(t), np.sin(t)), axis=1)
    regressor = NNDMD(
        look_forward=1,
        config_encoder=dict(
            input_size=2, hidden_sizes=[8], output_size=5, activations="tanh"
        ),
        config_decoder=dict(
            input_size=5, hidden_sizes=[8], output_size=2, activations="linear"
        ),
        batch_size=64,
        normalize=normalize,
        include_state=True,
        trainer_kwargs=dict(
            max_epochs=1,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            logger=False,
        ),
    )
    regressor.fit([x])

    phi = regressor.phi(x.T)

    state = x / (2.0 * x.std(axis=0)) if normalize else x
    assert phi.shape == (5, 50)
    np.testing.assert_allclose(phi[:2], state.T, rtol=1e-5)


@pytest.mark.parametrize("output_size", [2, 1], ids=["equal", "smaller"])
def test_nndmd_include_state_needs_a_learned_observable(output_size):
    """test if include_state=True is rejected when the encoder has no output left
    for a learned observable

    The state takes the first input_size outputs of the encoder, so output_size
    has to be larger than input_size.
    """
    with pytest.raises(ValueError, match="include_state"):
        NNDMD(
            config_encoder=dict(
                input_size=2,
                hidden_sizes=[8],
                output_size=output_size,
                activations="tanh",
            ),
            config_decoder=dict(
                input_size=output_size,
                hidden_sizes=[8],
                output_size=2,
                activations="linear",
            ),
            include_state=True,
        )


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


@pytest.mark.parametrize("lbfgs", [True, False], ids=["lbfgs", "adam"])
def test_nndmd_pickle_roundtrip(lbfgs, tmp_path):
    """test if a fitted nndmd regressor can be pickled, and if the unpickled
    regressor predicts the same as the original one, for both optimizers"""
    t = np.linspace(0, 2 * np.pi, 50)
    x = np.stack((np.cos(t), np.sin(t)), axis=1)
    regressor = NNDMD(
        look_forward=1,
        config_encoder=dict(
            input_size=2, hidden_sizes=[8], output_size=3, activations="tanh"
        ),
        config_decoder=dict(
            input_size=3, hidden_sizes=[8], output_size=2, activations="linear"
        ),
        batch_size=64,
        lbfgs=lbfgs,
        trainer_kwargs=dict(
            max_epochs=1, accelerator="cpu", default_root_dir=str(tmp_path)
        ),
    )
    regressor.fit(x)
    y = regressor.predict(x)

    restored = pickle.loads(pickle.dumps(regressor))

    np.testing.assert_array_equal(restored.predict(x), y)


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


# a new value for each parameter that the network of _small_nndmd is built from
NEW_NETWORK_PARAMS = dict(
    mode="Hamiltonian",
    dt=0.5,
    look_forward=3,
    config_encoder=dict(
        input_size=2, hidden_sizes=[8, 8], output_size=3, activations="tanh"
    ),
    config_decoder=dict(
        input_size=3, hidden_sizes=[8, 8], output_size=2, activations="linear"
    ),
    lbfgs=True,
    std_koopman=0.01,
    include_state=True,
)


def _assert_same_model(regressor, expected):
    """check that two fitted regressors have exactly the same network"""
    x = _spiral([1.0, 0.0], 18)
    np.testing.assert_array_equal(regressor.phi(x.T), expected.phi(x.T))
    np.testing.assert_array_equal(regressor.A, expected.A)
    np.testing.assert_array_equal(regressor.C, expected.C)


@pytest.mark.usefixtures("torch_seed")
@pytest.mark.parametrize("name", NEW_NETWORK_PARAMS)
def test_nndmd_fit_after_set_params_gives_the_model_of_the_constructor(name):
    """test if a parameter that set_params has changed reaches the network

    The constructor builds the network from its arguments, and set_params changes
    a parameter later. The next fit then has to give exactly the model that a
    regressor constructed with the new value gives, also if the regressor was
    already fitted with the old value. A network draws its weights from the global
    torch generator when it is built, so the generator is seeded before that fit
    for one regressor, and before the constructor for the other.

    One more fit, without a training step, has to leave the model as it is.
    """
    params = _small_nndmd(lbfgs=False).get_params()
    new_param = {name: NEW_NETWORK_PARAMS[name]}

    changed = NNDMD(**params)
    changed.fit(_training_spirals())
    changed.set_params(**new_param)
    torch.manual_seed(1)
    changed.fit(_training_spirals())

    torch.manual_seed(1)
    constructed = NNDMD(**{**params, **new_param})
    constructed.fit(_training_spirals())
    _assert_same_model(changed, constructed)

    changed.set_params(trainer_kwargs=dict(params["trainer_kwargs"], max_epochs=0))
    changed.fit(_training_spirals())
    _assert_same_model(changed, constructed)


@pytest.mark.usefixtures("torch_seed")
def test_nndmd_fit_uses_config_dicts_that_were_changed_in_place():
    """test if a change inside config_encoder and config_decoder reaches the network

    The regressor holds the same two dicts as before, so only a copy of their old
    content can tell that they have changed.
    """
    regressor = _small_nndmd(lbfgs=False)
    regressor.config_encoder["output_size"] = 4
    regressor.config_decoder["input_size"] = 4
    regressor.fit(_training_spirals())
    assert regressor.A.shape == (4, 4)


@pytest.mark.usefixtures("torch_seed")
def test_koopman_set_params_reaches_the_network_of_nndmd():
    """test if a parameter of NNDMD can be changed through pk.Koopman"""
    model = pk.Koopman(regressor=_small_nndmd(lbfgs=False))
    model.set_params(regressor__include_state=True)
    x = _spiral([1.0, 0.0], 18)
    model.fit(x)
    np.testing.assert_allclose(model.phi(x.T)[:2], x.T, rtol=1e-6)


@pytest.mark.usefixtures("torch_seed")
def test_nndmd_grid_search_fits_each_candidate_with_its_own_parameters():
    """test if the candidates of GridSearchCV are different models

    GridSearchCV clones the regressor and then sets the parameters of a candidate.
    The Koopman matrix of a Hamiltonian model is orthogonal whatever its weights
    are, and the one of a Standard model is not, so the distance from an orthogonal
    matrix tells which mode a candidate was fitted with.
    """

    def distance_from_orthogonal(regressor, trajectories):
        return np.linalg.norm(regressor.A @ regressor.A.T - np.eye(3))

    search = GridSearchCV(
        _small_nndmd(lbfgs=False),
        {"mode": ["Standard", "Hamiltonian"]},
        scoring=distance_from_orthogonal,
        cv=2,
        refit=False,
        error_score="raise",
    )
    search.fit(_training_spirals())

    standard, hamiltonian = search.cv_results_["mean_test_score"]
    assert standard > 1e-2
    assert hamiltonian < 1e-3


@pytest.mark.usefixtures("torch_seed")
@pytest.mark.parametrize(
    "hidden_sizes", [[8, 8], np.array([8, 8])], ids=["list", "array"]
)
def test_nndmd_second_fit_continues_from_the_trained_weights(hidden_sizes):
    """test if fit keeps the network when none of its parameters has changed

    The second fit takes no training step, so it has to leave the model exactly as
    the first one has trained it. batch_size and trainer_kwargs do change before
    it, but the network does not depend on them. The hidden sizes can be an array,
    and comparing dicts that hold arrays with == raises an error.
    """
    params = _small_nndmd(lbfgs=False).get_params()
    params["config_encoder"] = dict(params["config_encoder"], hidden_sizes=hidden_sizes)
    regressor = NNDMD(**params)
    regressor.fit(_training_spirals())
    trained = copy.deepcopy(regressor)

    regressor.set_params(
        batch_size=8, trainer_kwargs=dict(params["trainer_kwargs"], max_epochs=0)
    )
    regressor.fit(_training_spirals())
    _assert_same_model(regressor, trained)


@pytest.mark.usefixtures("torch_seed")
@pytest.mark.parametrize(
    "infer",
    [
        lambda regressor, x: regressor.predict(x),
        lambda regressor, x: regressor.simulate(x[:1], 3),
        lambda regressor, x: regressor.phi(x.T),
        lambda regressor, x: regressor.psi(x.T),
    ],
    ids=["predict", "simulate", "phi", "psi"],
)
def test_nndmd_fit_after_inference_trains_in_training_mode(infer):
    """test if a fit after predict, simulate, phi or psi trains in training mode

    These methods switch the network to evaluation mode, and the next fit continues
    the same network. Lightning 2.2 and later leave the mode to the caller. The
    test checks every module, because dropout or batch norm sit in submodules.
    """
    in_eval_mode = []

    class RecordModes(L.Callback):
        def on_train_start(self, trainer, pl_module):
            modules = pl_module.named_modules()
            in_eval_mode.append([name for name, m in modules if not m.training])

    regressor = _small_nndmd(lbfgs=False, callbacks=[RecordModes()])
    regressor.fit(_training_spirals())
    infer(regressor, _training_spirals()[0])
    regressor.fit(_training_spirals())

    assert in_eval_mode == [[], []]


def _small_nndmd_with_default_progress_bar(**trainer_kwargs):
    """return _small_nndmd without the setting that switches the progress bar off"""
    regressor = _small_nndmd(lbfgs=False, **trainer_kwargs)
    kwargs = dict(regressor.trainer_kwargs)
    del kwargs["enable_progress_bar"]
    regressor.set_params(trainer_kwargs=kwargs)
    return regressor


@pytest.mark.usefixtures("torch_seed")
def test_nndmd_fit_shows_the_tqdm_progress_bar_when_rich_is_installed(monkeypatch):
    """test if fit shows the tqdm progress bar also when rich is installed

    With rich, Lightning 2.6 shows a RichProgressBar by default. Where stdout is
    redirected on Windows with code page 936, that bar raises UnicodeEncodeError
    when the fit ends. The test pretends that rich is installed, so that it also
    runs where rich is not.
    """
    monkeypatch.setattr(callback_connector, "_RICH_AVAILABLE", True)
    regressor = _small_nndmd_with_default_progress_bar()
    regressor.fit(_training_spirals())

    assert isinstance(regressor.trainer.progress_bar_callback, TQDMProgressBar)


@pytest.mark.usefixtures("torch_seed")
def test_nndmd_second_fit_with_the_callbacks_of_the_caller_shows_one_bar():
    """test if a second fit with the callbacks list of trainer_kwargs works

    The tqdm bar of the first fit stays in that list, as the default callbacks of
    Lightning do, so the second fit must not add another one. Lightning raises an
    error for two progress bars.
    """
    callbacks = [L.Callback()]
    regressor = _small_nndmd_with_default_progress_bar(callbacks=callbacks)
    regressor.fit(_training_spirals())
    regressor.fit(_training_spirals())

    bars = [cb for cb in callbacks if isinstance(cb, TQDMProgressBar)]
    assert bars == [regressor.trainer.progress_bar_callback]


@pytest.mark.usefixtures("torch_seed")
@pytest.mark.parametrize(
    "trainer_kwargs, environment",
    [
        (dict(barebones=True), {}),
        ({}, {"PL_TRAINER_BAREBONES": "1"}),
        ({}, {"PL_TRAINER_ENABLE_PROGRESS_BAR": "0"}),
    ],
    ids=["barebones", "PL_TRAINER_BAREBONES", "PL_TRAINER_ENABLE_PROGRESS_BAR"],
)
def test_nndmd_fit_adds_no_progress_bar_when_the_trainer_switches_it_off(
    monkeypatch, trainer_kwargs, environment
):
    """test if fit adds no progress bar where the Trainer arguments switch it off

    Lightning raises an error for a progress bar in callbacks while the bar is
    off. Trainer arguments can also come from PL_TRAINER_* environment variables.
    """
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    regressor = _small_nndmd_with_default_progress_bar(**trainer_kwargs)
    regressor.fit(_training_spirals())

    assert regressor.trainer.progress_bar_callback is None


@pytest.mark.usefixtures("torch_seed")
def test_nndmd_fit_trains_a_network_that_was_put_into_the_regressor():
    """test if fit keeps a network that was assigned to _regressor

    Such a network can come from the checkpoint of an earlier fit, and it can have
    been built from other parameters than the regressor. No parameter of the
    regressor changes, so every fit has to train this network and not replace it.
    """
    network = _small_nndmd(lbfgs=False)._regressor
    regressor = NNDMD(trainer_kwargs=_small_nndmd(lbfgs=False).trainer_kwargs)
    regressor._regressor = network
    for _ in range(2):
        regressor.fit(_training_spirals())
        assert regressor._regressor is network


def _unpickled(regressor):
    return pickle.loads(pickle.dumps(regressor))


def _unpickled_from_1_2_4(regressor):
    """return the regressor as if 1.2.4 had pickled it, without _network_params"""
    regressor = _unpickled(regressor)
    vars(regressor).pop("_network_params", None)
    return regressor


@pytest.mark.usefixtures("torch_seed")
@pytest.mark.parametrize(
    "copy_regressor", [copy.deepcopy, _unpickled, _unpickled_from_1_2_4]
)
def test_nndmd_copy_keeps_its_network_until_a_parameter_changes(copy_regressor):
    """test if a copy of a fitted regressor is fitted again like the original

    A fit without a training step has to leave the model of the copy as it is.
    After mode is changed to Hamiltonian, the next fit has to give an orthogonal
    Koopman matrix.
    """
    regressor = _small_nndmd(lbfgs=False)
    regressor.fit(_training_spirals())

    copied = copy_regressor(regressor)
    copied.set_params(trainer_kwargs=dict(regressor.trainer_kwargs, max_epochs=0))
    copied.fit(_training_spirals())
    _assert_same_model(copied, regressor)

    copied.set_params(mode="Hamiltonian")
    copied.fit(_training_spirals())
    np.testing.assert_allclose(copied.A @ copied.A.T, np.eye(3), atol=1e-3)


@pytest.mark.usefixtures("torch_seed")
def test_nndmd_fit_rejects_include_state_without_a_learned_observable():
    """test if fit raises the error of the constructor and keeps the last model

    include_state=True needs an encoder with more outputs than inputs. The
    constructor checks this, and set_params can break it afterwards.
    """
    params = _small_nndmd(lbfgs=False).get_params()
    params["normalize"] = True
    params["config_encoder"] = dict(params["config_encoder"], output_size=2)
    params["config_decoder"] = dict(params["config_decoder"], input_size=2)
    with pytest.raises(ValueError, match="include_state") as constructor_error:
        NNDMD(**{**params, "include_state": True})

    regressor = NNDMD(**params)
    regressor.fit(_training_spirals())
    x = _spiral([1.0, 0.0], 18)
    y = regressor.predict(x)

    regressor.set_params(include_state=True)
    with pytest.raises(ValueError) as fit_error:
        regressor.fit(_training_spirals())
    assert str(fit_error.value) == str(constructor_error.value)
    np.testing.assert_array_equal(regressor.predict(x), y)


@pytest.mark.usefixtures("torch_seed")
@pytest.mark.parametrize(
    "bad_data",
    [
        pytest.param(np.zeros(5), id="one-dimensional"),
        pytest.param([np.zeros((5, 2), dtype=int)], id="integers"),
        pytest.param([np.zeros((5, 3))], id="three-columns"),
    ],
)
def test_nndmd_fit_that_fails_keeps_the_last_model(bad_data):
    """test if a new network replaces the last one only after it has been trained

    fit rejects the one-dimensional array itself. With the other data the trainer
    fails, before or in the first training step. If the network was replaced by
    then, predict would go on with one that was never trained.
    """
    regressor = _small_nndmd(lbfgs=False)
    regressor.fit(_training_spirals())
    x = _spiral([1.0, 0.0], 18)
    y = regressor.predict(x)

    regressor.set_params(mode="Hamiltonian")
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        regressor.fit(bad_data)
    np.testing.assert_array_equal(regressor.predict(x), y)
