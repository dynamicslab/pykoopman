"""Tests for NNDMD models with network weights that are set by hand.

In most tests the network is the exact model of a known system, so that the expected
values have a closed form. fit with max_epochs=0 prepares the normalization and the
matrices of the model and leaves the weights alone. The tests of the losses train for
one epoch and compute the losses from the weights.
"""
from __future__ import annotations

import numpy as np
import pykoopman as pk
import pytest
import torch
from lightning.pytorch.callbacks import LambdaCallback
from numpy.testing import assert_allclose
from scipy.linalg import expm

DT = 0.5
# The spiral turns by 0.6 radians per step, where torch.matrix_exp is accurate to 2e-7
# in single precision. For 0.4 radians without decay, its error is 6e-6.
OMEGA = 1.2
# The normalization modes "equal" and "max" differ only for states of different size.
SIZES = np.array([1.0, 50.0])
# Two orthonormal columns, and the quarter turn in the plane that they span
PLANE = np.array([[2, -2], [1, 2], [2, 1]]) / 3
QUARTER_TURN = PLANE @ np.array([[0, -1], [1, 0]]) @ PLANE.T
LOOK_FORWARD = 4
# NNDMD computes in single precision, and the errors of these tests are below 1e-6.
TOL = 1e-4


@pytest.fixture(autouse=True)
def torch_seed():
    """Seed the global torch generator, which NNDMD draws from, and restore it."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        yield


def spiral(start, n_samples, decay=0.2):
    """Sample SIZES * (Re z, Im z) of z(t) = start * exp((i OMEGA - decay) t)."""
    z = start * np.exp((1j * OMEGA - decay) * DT * np.arange(n_samples))
    return SIZES * np.column_stack([z.real, z.imag])


def spirals(lengths, phase=0.0, decay=0.2):
    """Return one spiral of each length, all with different starts."""
    return [
        spiral((1 + k) * np.exp(1j * (phase + k)), n_samples, decay)
        for k, n_samples in enumerate(lengths)
    ]


def assert_same_states(actual, expected):
    """Compare states, one per row, in units of SIZES."""
    assert_allclose(actual / SIZES, expected / SIZES, atol=TOL)


def make_nndmd(
    hidden_sizes, activations="linear", max_epochs=0, callbacks=None, **params
):
    """Return an NNDMD with 2 states, 3 observables and a linear decoder."""
    return pk.regression.NNDMD(
        dt=DT,
        config_encoder=dict(
            input_size=2,
            hidden_sizes=hidden_sizes,
            output_size=3,
            activations=activations,
        ),
        config_decoder=dict(
            input_size=3, hidden_sizes=hidden_sizes, output_size=2, activations="linear"
        ),
        batch_size=32,
        trainer_kwargs=dict(
            max_epochs=max_epochs,
            callbacks=callbacks,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            logger=False,
        ),
        **params,
    )


def set_weights(regressor, weights):
    """Give each parameter of the network the value of the same name in weights."""
    parameters = dict(regressor._regressor.named_parameters())
    assert parameters.keys() == weights.keys()
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(torch.tensor(weights[name]))


@pytest.fixture(
    params=[
        # mode, decay, options of the normalization, and what fit then divides the
        # states by, given the standard deviations of the training data
        ("Standard", 0.2, dict(normalize=False), lambda std: np.ones(2)),
        ("Dissipative", 0.2, dict(), lambda std: 2.0 * std),
        (
            "Hamiltonian",
            0.0,
            dict(normalize_mode="max", normalize_std_factor=0.5),
            lambda std: np.full(2, 0.5 * std.max()),
        ),
    ],
    ids=["standard-raw", "dissipative-equal", "hamiltonian-max"],
)
def spiral_model(request):
    """Return a model with the exact network of a spiral, its matrix K and the decay.

    The observables are PLANE @ (x / SIZES), the spiral in a tilted plane. K turns this
    plane by OMEGA per unit of time, and all directions decay at the same rate.
    """
    mode, decay, options, divisor_of = request.param
    data = spirals((2, 3, 4, 9), decay=decay)
    divisor = divisor_of(np.vstack(data).std(axis=0))
    K = OMEGA * QUARTER_TURN - decay * np.eye(3)
    # Two of the operators build K from off_diagonal - off_diagonal.T.
    operator = {
        "Standard": {"K": K},
        "Dissipative": {"off_diagonal": np.triu(K, 1), "diagonal": np.diag(K)},
        "Hamiltonian": {"off_diagonal": np.triu(K, 1)},
    }
    weights = {
        "_encoder.layers.0.weight": np.diag(divisor / SIZES),
        "_encoder.layers.1.weight": PLANE,
        "_decoder.layers.0.weight": PLANE.T,
        "_decoder.layers.1.weight": np.diag(SIZES / divisor),
        **{f"_koopman_propagator.{k}": v for k, v in operator[mode].items()},
    }
    regressor = make_nndmd(hidden_sizes=[2], mode=mode, **options)
    set_weights(regressor, weights)
    model = pk.Koopman(regressor=regressor, quiet=True).fit(data, dt=DT)
    return model, K, decay


def test_exact_nndmd_follows_the_spiral(spiral_model):
    model, _, decay = spiral_model
    regressor = model.regressor
    x = spiral(0.7 - 0.4j, 9, decay)

    assert_same_states(regressor.simulate(x[:1], n_steps=8), x)
    assert_same_states(regressor.predict(x[:-3], n=3), x[3:])
    assert_same_states(model.simulate(x[0], n_steps=8), x[1:])
    assert_same_states(model.predict(x[:-1]), x[1:])
    # A single state may be given as a vector
    assert_same_states(regressor.simulate(x[0], n_steps=8), x)
    assert_same_states(regressor.predict(x[0], n=3), x[3:4])


def test_exact_nndmd_matrices_have_their_closed_form(spiral_model):
    model, K, decay = spiral_model
    regressor = model.regressor
    x = spiral(0.7 - 0.4j, 9, decay)

    assert_allclose(model.A, expm(DT * K), atol=TOL)
    assert_allclose(regressor.coef_, expm(DT * K), atol=TOL)
    assert_same_states(model.C.T, PLANE * SIZES)
    assert_allclose(model.phi(x.T), PLANE @ (x / SIZES).T, atol=TOL)
    # A single state may be given as a vector
    assert_allclose(regressor.phi(x[0]), PLANE @ (x[:1] / SIZES).T, atol=TOL)

    eigenvalues = model.continuous_lamda_array
    assert_allclose(
        eigenvalues[np.argsort(eigenvalues.imag)],
        [-decay - 1j * OMEGA, -decay, -decay + 1j * OMEGA],
        atol=TOL,
    )
    # psi gives the coordinates of a state in the modes W. Each step multiplies every
    # coordinate by its eigenvalue.
    modes_after_3_steps = regressor.W @ np.diag(regressor.eigenvalues_**3)
    assert_same_states((modes_after_3_steps @ regressor.psi(x[:-3].T)).T, x[3:])


def test_nndmd_with_include_state_follows_a_nonlinear_system():
    # x1' = -0.4 x1, x2' = -1.6 x2 + 30 |x1| is linear in x1, x2 and |x1|. The first
    # two observables come from include_state=True, and the encoder has to provide
    # |x1| = relu(x1) + relu(-x1). Each of its two hidden layers holds both terms.
    def flow(x1, x2, n_samples):
        t = DT * np.arange(n_samples)
        slow, fast = np.exp(-0.4 * t), np.exp(-1.6 * t)
        return np.column_stack([x1 * slow, x2 * fast + 25 * abs(x1) * (slow - fast)])

    data = [flow(1.0, 0.0, 9), flow(-2.0, 30.0, 4)]
    divisor = 2.0 * np.vstack(data).std(axis=0)
    coupling = 30 * divisor[0] / divisor[1]
    weights = {
        "_encoder.layers.0.weight": np.array([[1, 0], [-1, 0]]),
        "_encoder.layers.0.bias": np.zeros(2),
        "_encoder.layers.2.weight": np.array([[1, -1], [-1, 1]]),
        "_encoder.layers.2.bias": np.zeros(2),
        "_encoder.layers.4.weight": np.array([[1, 1]]),
        "_decoder.layers.0.weight": np.eye(2, 3),
        "_decoder.layers.1.weight": np.eye(2),
        "_decoder.layers.2.weight": np.eye(2),
        "_koopman_propagator.K": np.array(
            [[-0.4, 0, 0], [0, -1.6, coupling], [0, 0, -0.4]]
        ),
    }
    regressor = make_nndmd(hidden_sizes=[2, 2], activations="relu", include_state=True)
    set_weights(regressor, weights)
    model = pk.Koopman(regressor=regressor, quiet=True).fit(data, dt=DT)

    for x1 in (0.7, -0.7):
        x = flow(x1, 10.0, 9)
        observables = np.column_stack([x, abs(x[:, 0])]) / divisor[[0, 1, 0]]
        assert_allclose(model.phi(x.T), observables.T, atol=TOL)
        assert_same_states(model.simulate(x[0], n_steps=8), x[1:])
        assert_same_states(model.predict(x[:-1]), x[1:])


def test_nndmd_normalization_accepts_a_state_that_never_changes():
    # The second state has standard deviation 0, as a fixed boundary value has. The
    # network is the identity, so the model has to return every state it is given.
    x = np.array([[1.0, 3.0], [-0.5, 3.0], [0.2, 3.0]])
    weights = {
        "_encoder.layers.0.weight": np.eye(3, 2),
        "_decoder.layers.0.weight": np.eye(2, 3),
        "_koopman_propagator.K": np.zeros((3, 3)),
    }
    regressor = make_nndmd(hidden_sizes=[])
    set_weights(regressor, weights)
    model = pk.Koopman(regressor=regressor, quiet=True).fit([x], dt=DT)

    assert_allclose(model.predict(x), x, atol=TOL)


def make_inexact_nndmd(look_forward=LOOK_FORWARD, **params):
    """Return an NNDMD without hidden layers that is not exact for the spirals.

    It halves the states, and its observables turn but do not decay. All terms of its
    losses then have a similar size.
    """
    regressor = make_nndmd(
        hidden_sizes=[], max_epochs=1, look_forward=look_forward, **params
    )
    weights = {
        "_encoder.layers.0.weight": PLANE,
        "_decoder.layers.0.weight": 0.5 * PLANE.T,
        "_koopman_propagator.K": OMEGA * QUARTER_TURN,
    }
    set_weights(regressor, weights)
    return regressor


def losses_by_hand(regressor, trajectories):
    """Return the RNN and the reconstruction loss of a network without hidden layers.

    Every state with look_forward successors starts one sample, whose targets are
    these successors. A trajectory with fewer successors gives one sample, which starts
    at its first state and has all its successors as targets.
    """
    look_forward = regressor.look_forward
    encoder, decoder, K = (
        regressor._regressor.get_parameter(name).detach().numpy().astype(float)
        for name in (
            "_encoder.layers.0.weight",
            "_decoder.layers.0.weight",
            "_koopman_propagator.K",
        )
    )
    prediction, start, target = [], [], []  # errors
    for x in trajectories:
        for i in range(max(len(x) - look_forward, 1)):
            observables = encoder @ x[i]
            start.append(decoder @ observables - x[i])
            for successor in x[i + 1 : i + 1 + look_forward]:
                observables = expm(DT * K) @ observables
                prediction.append(decoder @ observables - successor)
                target.append(decoder @ encoder @ successor - successor)
    rnn_loss = np.mean(np.square(prediction))
    rec_loss = np.mean(np.square(start)) + np.mean(np.square(target))
    return rnn_loss, rec_loss


def record_losses(losses):
    """Return a callback that appends every training loss to the list losses."""
    return LambdaCallback(
        on_before_backward=lambda trainer, network, loss: losses.append(loss.item())
    )


@pytest.mark.parametrize("lbfgs", [False, True], ids=["adam", "lbfgs"])
@pytest.mark.parametrize("lengths", [(2, 3, 4, 9), (2, 3, 4)], ids=["mixed", "short"])
def test_koopman_trains_nndmd_on_all_successors_up_to_look_forward(lengths, lbfgs):
    losses = []
    data = spirals(lengths)
    divisor = 2.0 * np.vstack(data).std(axis=0)
    regressor = make_inexact_nndmd(lbfgs=lbfgs, callbacks=[record_losses(losses)])
    expected = sum(losses_by_hand(regressor, [x / divisor for x in data]))

    pk.Koopman(regressor=regressor, quiet=True).fit(data, dt=DT)

    # All samples are in one batch, so the first loss is that of the initial weights.
    assert_allclose(losses[0], expected, rtol=TOL)


def test_koopman_trains_nndmd_on_every_step_of_a_single_trajectory():
    losses = []
    x = spiral(1.0, 9)
    regressor = make_inexact_nndmd(
        look_forward=1, normalize=False, callbacks=[record_losses(losses)]
    )
    expected = sum(losses_by_hand(regressor, [x]))

    pk.Koopman(regressor=regressor, quiet=True).fit(x, dt=DT)

    assert_allclose(losses[0], expected, rtol=TOL)


@pytest.mark.parametrize("lengths", [(2, 3, 4, 9), (2, 3, 4)], ids=["mixed", "short"])
def test_nndmd_validation_losses_leave_out_the_padding(lengths):
    data, validation = spirals((9, 2)), spirals(lengths, phase=2.0)
    divisor = 2.0 * np.vstack(data).std(axis=0)
    normalized = [x / divisor for x in validation]
    regressor = make_inexact_nndmd()

    pk.Koopman(regressor=regressor, quiet=True).fit(data, validation, dt=DT)

    # They are logged after the training epoch, so they belong to the final weights.
    metrics = regressor.trainer.callback_metrics
    logged = [float(metrics["val_rnn_loss"]), float(metrics["val_rec_loss"])]
    assert_allclose(logged, losses_by_hand(regressor, normalized), rtol=TOL)
