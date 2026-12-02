"""Tests for pykoopman.regression objects and methods."""
from __future__ import annotations

import pickle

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
