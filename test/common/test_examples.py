from __future__ import annotations

import re
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pykoopman.common.examples as examples
import pytest
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pykoopman.common.examples import advance_linear_system
from pykoopman.common.examples import drss
from pykoopman.common.examples import forced_duffing
from pykoopman.common.examples import Linear2Ddynamics
from pykoopman.common.examples import lorenz
from pykoopman.common.examples import rev_dvdp
from pykoopman.common.examples import rk4
from pykoopman.common.examples import sine_wave
from pykoopman.common.examples import slow_manifold
from pykoopman.common.examples import square_wave
from pykoopman.common.examples import torus_dynamics
from pykoopman.common.examples import vdp_osc


def test_drss_shapes():
    n_states = 3
    n_controls = 2
    n_measurements = 4
    A, B, C = drss(n=n_states, p=n_controls, m=n_measurements)
    assert A.shape == (n_states, n_states)
    assert B.shape == (n_states, n_controls)
    assert C.shape == (n_measurements, n_states)


def test_drss_identity_measurement():
    # If m=0, C should be identity
    n_states = 3
    A, B, C = drss(n=n_states, m=0)
    assert C.shape == (n_states, n_states)
    np.testing.assert_array_equal(C, np.eye(n_states))


def test_advance_linear_system():
    n = 2
    A = np.eye(n)
    B = np.eye(n)
    C = np.eye(n)
    x0 = np.array([1.0, 1.0])
    # consistent for 1 step
    # n_steps to simulate
    n_steps = 2
    # Expanding u to match steps if needed, but the function handles 1D u as row vector
    # Let's provide u of shape (p, n_steps-1)
    u_seq = np.ones((n, n_steps - 1))

    x, y = advance_linear_system(x0, u_seq, n_steps, A, B, C)

    # x shape should be (n, n_steps)?? Wait, let's check docstring or implementation.
    # Implementation: x = np.zeros([n, len(x0)]) -> Wait, len(x0) is n.
    # The implementation:
    # x = np.zeros([n, len(x0)]) ??? No, x0 is (n,). len(x0) is n.
    # But usually x should be (n_states, n_time_steps).
    # docstring says: returns x of shape (n, len(x0)).
    # This seems like a potential bug or confusion in docstring vs code
    # if n_steps != n_states.
    # Let's look at code: 'x = np.zeros([n, len(x0)])'
    # where n is passed as arg 'n' (steps).
    # The argument name 'n' shadows dimension 'n'.
    # In function def: advance_linear_system(x0, u, n, ...):
    # n is "Number of steps to simulate"
    # But inside: x = np.zeros([n, len(x0)])
    # So dim 0 is n (steps), dim 1 is len(x0) (states?).
    # Usually states are rows or columns.
    # If n=steps, then x is (steps, states) or (states, steps).
    # Code: x[0, :] = x0. So x is (steps, states).

    # x has shape (n_steps, n_states)
    assert x.shape == (n_steps, len(x0))
    assert y.shape == (n_steps, C.shape[0])


def test_vdp_osc_rk4():
    t = 0
    x = np.array([[1.0], [0.5]])
    u = 0.0
    dt = 0.01

    # Check vdp_osc structure
    dx = vdp_osc(t, x, u)
    assert dx.shape == x.shape

    # Check rk4 integration step
    x_next = rk4(t, x, u, dt, vdp_osc)
    assert x_next.shape == x.shape
    assert not np.array_equal(x, x_next)


def test_rk4_is_fourth_order_accurate():
    # dx/dt = -x with x(0) = 1 has the exact solution x(T) = exp(-T). Halving
    # the step of a fourth-order scheme should reduce the global error by
    # roughly a factor of 2**4.
    def decay(t, x, u):
        return -x

    T = 1.0
    errors = []
    for dt in (0.1, 0.05):
        x = np.array([[1.0]])
        t = 0.0
        for _ in range(int(round(T / dt))):
            x = rk4(t, x, 0.0, dt, decay)
            t += dt
        errors.append(abs(x[0, 0] - np.exp(-T)))

    observed_order = np.log2(errors[0] / errors[1])
    assert 3.8 < observed_order < 4.2


def test_rk4_evaluates_stages_at_intermediate_times():
    # For dx/dt = 3 t**2 the RK4 update reduces to Simpson's rule, which is
    # exact for this integrand: x(1.5) - x(1.0) = 1.5**3 - 1.0**3 = 2.375.
    def quadratic_rate(t, x, u):
        return 3.0 * t**2 * np.ones_like(x)

    x_next = rk4(1.0, np.array([[0.0]]), 0.0, 0.5, quadratic_rate)
    assert np.isclose(x_next[0, 0], 2.375)


def test_square_and_sine_wave():
    # Just smoke tests to ensure they run/return floats
    val_sq = square_wave(10)
    assert (
        isinstance(val_sq, float)
        or isinstance(val_sq, int)
        or isinstance(val_sq, np.float64)
    )

    val_sin = sine_wave(10)
    assert isinstance(val_sin, float) or isinstance(val_sin, np.floating)


def test_lorenz():
    x = [10.0, 10.0, 10.0]
    t = 0.0
    dx = lorenz(x, t)
    assert len(dx) == 3


def test_rev_dvdp():
    x = np.array(
        [[1.0], [0.5]]
    )  # needs to be 2D array (2, 1) based on code usage of x[0,:]?
    # Code: x[0,:] - ...
    # So if we pass (2, 1), x[0,:] is shape (1,).
    t = 0
    x_next = rev_dvdp(t, x)
    assert x_next.shape == x.shape


def test_linear_2d_dynamics():
    sys = Linear2Ddynamics()
    x = np.array([[1.0], [1.0]])

    # Test linear_map
    y = sys.linear_map(x)
    assert y.shape == x.shape

    # Test collect_data
    n_int = 10
    n_traj = 1
    X, Y = sys.collect_data(x, n_int, n_traj)
    # shapes: (n_states, n_int * n_traj)
    assert X.shape == (2, n_int * n_traj)
    assert Y.shape == (2, n_int * n_traj)


def test_slow_manifold():
    model = slow_manifold()
    x = np.array([[0.1], [0.1]])  # (2, 1) to match usage of x[0, :]

    # Test sys
    t = 0
    u = 0
    dx = model.sys(t, x, u)
    assert dx.shape == x.shape

    # Test simulate (requires x0 to be (2, 1))
    x0 = np.array([[0.1], [0.1]])
    n_int = 100
    X = model.simulate(x0, n_int)
    assert X.shape == (2, n_int * 1)  # n_traj is 1


def test_forced_duffing():
    dt = 0.01
    d = 0.1
    alpha = 1.0
    beta = 1.0
    model = forced_duffing(dt, d, alpha, beta)

    assert model.n_states == 2

    # Test sys
    t = 0
    x = np.array([[1.0], [1.0]])
    u = 0.0
    dx = model.sys(t, x, u)
    assert dx.shape == x.shape

    # Test simulate
    x0 = np.array([[1.0], [1.0]])
    n_int = 10
    u_seq = np.zeros((n_int, 1))  # (n_int, n_traj) ?
    # collect_data_discrete uses u[step, :] which implies u is (n_int, n_traj) ??
    # Let's check simulate implementation: u is passed as (n_int, ...?)
    # simulate(x0, n_int, u) -> u[step, :]
    # if x0 has n_traj=1.

    # Wait, in forced_duffing.simulate:
    # u[step, :] is passed to rk4.
    # if u is (n_int, 1), u[step,:] is shape (1,).
    # sys takes u.
    # sys implementation: ... + u
    # if u is scalar or (1,) it broadcasts.

    X = model.simulate(x0, n_int, u_seq)
    assert X.shape == (2, n_int * 1)

    # Test collect_data_continuous
    u_static = 0.0
    X_c, Y_c = model.collect_data_continuous(x0, u_static)
    assert X_c.shape == x0.shape
    assert Y_c.shape == x0.shape

    # Test collect_data_discrete
    X_d, Y_d = model.collect_data_discrete(x0, n_int, u_seq)
    assert X_d.shape == (2, n_int * 1)
    assert Y_d.shape == (2, n_int * 1)


@pytest.fixture
def clean_figures():
    # Other plotting tests leave their figures open. Start from none, so that
    # plt.get_fignums() lists only the figures of the helper under test, and
    # close those afterwards.
    plt.close("all")
    yield
    plt.close("all")


def assert_draws_steps(ax, X, Y):
    # visualize_state_space draws each step of each trajectory as one line,
    # the segment from the state X[:, k] to its image Y[:, k] in the (x1, x2)
    # plane. The order of the lines does not matter.
    drawn = np.array([[*line.get_xdata(), *line.get_ydata()] for line in ax.lines])
    expected = np.column_stack([X[0], Y[0], X[1], Y[1]])
    assert drawn.shape == expected.shape
    np.testing.assert_allclose(
        drawn[np.lexsort(drawn.T)], expected[np.lexsort(expected.T)]
    )


def test_forced_duffing_visualize_trajectories(clean_figures):
    model = forced_duffing(0.01, 0.1, 1.0, 1.0)
    n_traj, n_int = 2, 50
    x0 = np.array([[1.0, -0.5], [0.0, 0.5]])
    X = model.simulate(x0, n_int, np.zeros((n_int, n_traj)))
    t = model.dt * np.arange(1, n_int + 1)

    with patch("matplotlib.pyplot.show") as mock_show:
        model.visualize_trajectories(t, X, n_traj)

    mock_show.assert_not_called()
    assert len(plt.get_fignums()) == 1
    ax_x1, ax_x2 = plt.gcf().axes
    assert ax_x1.get_ylabel() == r"$x_1$"
    assert ax_x2.get_ylabel() == r"$x_2$"
    # Each panel has one line for each trajectory, of x1 on the left and of
    # x2 on the right.
    for ax, state in ((ax_x1, 0), (ax_x2, 1)):
        assert len(ax.lines) == n_traj
        for traj_idx, line in enumerate(ax.lines):
            np.testing.assert_allclose(line.get_xdata(), t)
            np.testing.assert_allclose(line.get_ydata(), X[state, traj_idx::n_traj])


def test_forced_duffing_visualize_state_space(clean_figures):
    model = forced_duffing(0.01, 0.1, 1.0, 1.0)
    n_traj, n_int = 2, 20
    x0 = np.array([[1.0, -0.5], [0.0, 0.5]])
    X, Y = model.collect_data_discrete(x0, n_int, np.zeros((n_int, n_traj)))

    with patch("matplotlib.pyplot.show") as mock_show:
        model.visualize_state_space(X, Y, n_traj)

    mock_show.assert_not_called()
    assert len(plt.get_fignums()) == 1
    (ax,) = plt.gcf().axes
    assert ax.get_xlabel() == r"$x_1$"
    assert ax.get_ylabel() == r"$x_2$"
    assert_draws_steps(ax, X, Y)


def assert_columns_show_modes(fig, x, phi, eigvals, modes):
    # Column j of the figure from visualize_modes shows mode modes[j]: its
    # eigenvalue in the title of the top row, and the real (top) and imaginary
    # (bottom) part of phi[:, modes[j]] as the colours of a scatter over x.
    assert len(fig.axes) == 2 * len(modes)
    axs = np.array(fig.axes).reshape(2, len(modes))
    for j, i in enumerate(modes):
        assert axs[0, j].get_title() == r"$\lambda$=" + f"{eigvals[i]:2.3f}"
        (real_part,) = axs[0, j].collections
        (imag_part,) = axs[1, j].collections
        np.testing.assert_allclose(real_part.get_offsets(), x.T)
        np.testing.assert_allclose(imag_part.get_offsets(), x.T)
        np.testing.assert_allclose(real_part.get_array(), np.real(phi[:, i]))
        np.testing.assert_allclose(imag_part.get_array(), np.imag(phi[:, i]))


def test_linear_2d_dynamics_visualize_modes(clean_figures):
    sys = Linear2Ddynamics()
    A = np.array([[0.8, -0.05], [0, 0.7]])
    x = np.random.rand(2, 30)
    # Koopman eigenfunctions of a linear map are x projected on the left
    # eigenvectors of A. The factor 1j gives the second one an imaginary part.
    eigvals, left_eigvecs = np.linalg.eig(A.T)
    phi = (x.T @ left_eigvecs) * np.array([1.0, 1j])

    sys.visualize_modes(x, phi, eigvals)

    assert len(plt.get_fignums()) == 1
    axs = np.array(plt.gcf().axes).reshape(2, 2)
    for j in range(2):
        assert axs[0, j].get_title() == r"$\lambda$=" + f"{eigvals[j]:2.3f}"
        (real_part,) = axs[0, j].collections
        (imag_part,) = axs[1, j].collections
        np.testing.assert_allclose(real_part.get_offsets(), x.T)
        np.testing.assert_allclose(imag_part.get_offsets(), x.T)
        np.testing.assert_allclose(real_part.get_array(), np.real(phi[:, j]))
        np.testing.assert_allclose(imag_part.get_array(), np.imag(phi[:, j]))


def test_linear_2d_dynamics_visualize_modes_order(clean_figures):
    # Complex modes, so that the imaginary row shows which mode it draws too.
    rng = np.random.default_rng(4)
    x = rng.random((2, 30))
    phi = rng.random((30, 3)) + 1j * rng.random((30, 3))
    eigvals = np.array([0.9, 0.8, 0.7])

    Linear2Ddynamics().visualize_modes(x, phi, eigvals, order=[2, 0, 1])

    assert len(plt.get_fignums()) == 1
    assert_columns_show_modes(plt.gcf(), x, phi, eigvals, [2, 0, 1])


def test_linear_2d_dynamics_visualize_modes_single_mode(clean_figures):
    # With one mode plt.subplots(2, 1) returns a 1-D array of axes unless it is
    # told not to squeeze, and visualize_modes indexes the axes by row and
    # column.
    sys = Linear2Ddynamics()
    x = np.random.rand(2, 30)
    phi = np.random.rand(30, 1)
    eigvals = np.array([0.8])

    sys.visualize_modes(x, phi, eigvals)

    top, bottom = plt.gcf().axes
    assert top.get_title() == r"$\lambda$=0.800"
    (real_part,) = top.collections
    (imag_part,) = bottom.collections
    np.testing.assert_allclose(real_part.get_array(), phi[:, 0])
    np.testing.assert_allclose(imag_part.get_array(), 0.0)


def test_linear_2d_dynamics_visualize_modes_draws_ten_modes_at_most(clean_figures):
    rng = np.random.default_rng(0)
    x = rng.random((2, 30))
    phi = rng.random((30, 12)) + 1j * rng.random((30, 12))
    eigvals = np.linspace(1.0, 0.2, 12)

    Linear2Ddynamics().visualize_modes(x, phi, eigvals)

    assert len(plt.get_fignums()) == 1
    assert_columns_show_modes(plt.gcf(), x, phi, eigvals, list(range(10)))


def test_linear_2d_dynamics_visualize_modes_long_order(clean_figures):
    # An order longer than ten entries is drawn up to its tenth entry, like the
    # modes without an order. The tutorial on Koopman eigenfunctions of a 2D
    # linear system passes such an order once its observables give 15 modes.
    rng = np.random.default_rng(1)
    x = rng.random((2, 30))
    phi = rng.random((30, 12)) + 1j * rng.random((30, 12))
    eigvals = np.linspace(1.0, 0.2, 12)
    order = [11, 3, 7, 0, 9, 5, 2, 10, 1, 8, 6, 4]

    Linear2Ddynamics().visualize_modes(x, phi, eigvals, order=order)

    assert len(plt.get_fignums()) == 1
    first_ten = [11, 3, 7, 0, 9, 5, 2, 10, 1, 8]
    assert_columns_show_modes(plt.gcf(), x, phi, eigvals, first_ten)


def test_linear_2d_dynamics_visualize_modes_short_order(clean_figures):
    # An order shorter than the number of modes draws one column for each of
    # its entries and no empty columns.
    rng = np.random.default_rng(2)
    x = rng.random((2, 30))
    phi = rng.random((30, 5)) + 1j * rng.random((30, 5))
    eigvals = np.array([0.9, 0.8, 0.7, 0.6, 0.5])

    Linear2Ddynamics().visualize_modes(x, phi, eigvals, order=[3, 1])

    assert len(plt.get_fignums()) == 1
    assert_columns_show_modes(plt.gcf(), x, phi, eigvals, [3, 1])


@pytest.fixture
def torus():
    # A small torus keeps the surfaces cheap: 31 x 31 faces for each mode.
    return torus_dynamics(n_states=32, sparsity=3, freq_max=3)


@pytest.fixture
def bounded_rand(monkeypatch):
    # torus_dynamics.setup() redraws a wavenumber pair until it finds one that
    # is not in use yet, and loops forever once none is left. Fail the test
    # after far more draws than any satisfiable setup needs, instead of hanging.
    rand = np.random.rand
    n_calls = 0

    def counted_rand(*args):
        nonlocal n_calls
        n_calls += 1
        if n_calls > 10_000:
            pytest.fail("torus_dynamics.setup() kept drawing wavenumber pairs")
        return rand(*args)

    monkeypatch.setattr(np.random, "rand", counted_rand)


@pytest.mark.parametrize(
    "n_states, freq_max, pairs",
    [
        # 8 / (3 + 1) = 2, so each wavenumber is 1 or 2.
        (8, 3, {(1, 1), (1, 2), (2, 1), (2, 2)}),
        # 10 / (3 + 1) = 2.5 rounds up, so each wavenumber is 1, 2 or 3.
        (
            10,
            3,
            {(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)},
        ),
    ],
)
def test_torus_dynamics_sparsity_equal_to_the_number_of_pairs(
    bounded_rand, n_states, freq_max, pairs
):
    # With one nonzero Fourier coefficient for every available pair, setup()
    # has to place each pair exactly once.
    torus = torus_dynamics(n_states=n_states, sparsity=len(pairs), freq_max=freq_max)

    assert {tuple(row) for row in torus.J.tolist()} == pairs


@pytest.mark.parametrize(
    "n_states, freq_max, sparsity, n_pairs", [(8, 3, 5, 4), (10, 3, 10, 9)]
)
def test_torus_dynamics_rejects_sparsity_above_the_number_of_pairs(
    bounded_rand, n_states, freq_max, sparsity, n_pairs
):
    with pytest.raises(ValueError) as excinfo:
        torus_dynamics(n_states=n_states, sparsity=sparsity, freq_max=freq_max)

    message = str(excinfo.value)
    assert f"n_states={n_states}" in message
    assert f"freq_max={freq_max}" in message
    assert f"sparsity={sparsity}" in message
    assert re.search(rf"\b{n_pairs}\b", message)


def test_torus_dynamics_setup_rejects_sparsity_raised_after_construction(
    bounded_rand,
):
    torus = torus_dynamics(n_states=8, sparsity=4, freq_max=3)
    torus.sparsity = 5

    with pytest.raises(ValueError, match="sparsity=5"):
        torus.setup()


def test_torus_dynamics_viz_setup(torus):
    torus.viz_setup()

    n = torus.n_states
    assert torus.Xgrid.shape == (n, n)
    assert torus.Ygrid.shape == (n, n)
    assert torus.Zgrid.shape == (n, n)
    # The grid lies on a torus with major radius 2 and minor radius 1.
    distance_to_axis = np.sqrt(torus.Xgrid**2 + torus.Ygrid**2)
    np.testing.assert_allclose((distance_to_axis - 2) ** 2 + torus.Zgrid**2, 1.0)


def test_torus_dynamics_viz_torus(torus, clean_figures):
    n = torus.n_states
    ax = plt.figure().add_subplot(projection="3d")

    surface = torus.viz_torus(ax, np.ones((n, n)))

    assert isinstance(surface, Poly3DCollection)
    assert ax.collections[:] == [surface]
    np.testing.assert_allclose(ax.get_zlim(), (-3.01, 3.01))
    # The colour scale is symmetric about zero, so a constant positive field
    # sits at its upper end. Draw first: older matplotlib releases set the
    # face colours of a 3D collection only at draw time.
    ax.figure.canvas.draw()
    facecolors = surface.get_facecolor()
    assert len(facecolors) == (n - 1) ** 2
    np.testing.assert_allclose(
        np.unique(facecolors, axis=0), [torus.cmap_torus(1.0)], atol=1e-12
    )


def test_torus_dynamics_viz_all_modes(torus, clean_figures):
    fig = torus.viz_all_modes()

    assert isinstance(fig, Figure)
    assert plt.get_fignums() == [fig.number]
    assert len(fig.axes) == torus.sparsity
    for ax in fig.axes:
        assert isinstance(ax, Axes3D)
        assert not ax.axison
        (surface,) = ax.collections
        assert isinstance(surface, Poly3DCollection)


def test_torus_dynamics_viz_all_modes_draws_fourier_modes(torus, clean_figures):
    # Without modes, panel k draws the k-th Fourier mode of the torus, the real
    # part of the inverse FFT of a unit coefficient at the wavenumbers J[k]:
    # cos(2 pi (J[k, 0] r + J[k, 1] c) / n) / n**2 at grid point (r, c).
    n = torus.n_states
    r, c = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")

    with patch.object(torus, "viz_torus", wraps=torus.viz_torus) as viz_torus:
        fig = torus.viz_all_modes()

    assert viz_torus.call_count == torus.sparsity
    for k, (ax, call) in enumerate(zip(fig.axes, viz_torus.call_args_list)):
        j0, j1 = torus.J[k]
        expected = np.cos(2 * np.pi * (j0 * r + j1 * c) / n) / n**2
        assert call.args[0] is ax
        np.testing.assert_allclose(call.args[1], expected, atol=1e-12)


def test_torus_dynamics_viz_all_modes_draws_given_modes(torus, clean_figures):
    n = torus.n_states
    modes = np.random.randn(n**2, torus.sparsity)

    with patch.object(torus, "viz_torus", wraps=torus.viz_torus) as viz_torus:
        fig = torus.viz_all_modes(modes)

    assert viz_torus.call_count == torus.sparsity
    for k, (ax, call) in enumerate(zip(fig.axes, viz_torus.call_args_list)):
        assert call.args[0] is ax
        np.testing.assert_array_equal(call.args[1], modes[:, k].reshape(n, n))


def test_torus_dynamics_viz_all_modes_fewer_modes_than_sparsity(torus, clean_figures):
    # The DMD tutorial on the torus passes every other column of the fitted
    # modes, which can be fewer than the sparsity of the torus. Each of them
    # is drawn, in its own axes.
    n = torus.n_states
    modes = np.random.default_rng(3).standard_normal((n**2, 2))

    with patch.object(torus, "viz_torus", wraps=torus.viz_torus) as viz_torus:
        fig = torus.viz_all_modes(modes)

    assert len(fig.axes) == 2
    assert viz_torus.call_count == 2
    for k, (ax, call) in enumerate(zip(fig.axes, viz_torus.call_args_list)):
        assert call.args[0] is ax
        np.testing.assert_array_equal(call.args[1], modes[:, k].reshape(n, n))


class _NanFilledNumpy:
    """numpy, except that np.ndarray and np.empty return memory filled with NaN.

    Neither initializes its memory. NaN is one legal content, so a result that
    depends on that memory shows up every time, whatever the allocator happens
    to return on a given machine.
    """

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def ndarray(shape, dtype=float):
        return np.full(shape, np.nan, dtype=dtype)

    empty = ndarray


def test_torus_advance_discrete_time_matches_advance(monkeypatch):
    # Without control, stepping the Fourier coefficients by exp((d + 2 pi i f) dt)
    # must reproduce the continuous-time solution of advance, in Fourier space
    # and in physical space, for every snapshot.
    monkeypatch.setattr(examples, "np", _NanFilledNumpy())
    torus = torus_dynamics(n_states=16, sparsity=3, freq_max=3)
    torus.advance(60, dt=0.1)
    x_exact, xhat_exact = torus.X.copy(), torus.Xhat.copy()

    torus.advance_discrete_time(60, dt=0.1)

    np.testing.assert_allclose(torus.Xhat, xhat_exact, atol=1e-12)
    np.testing.assert_allclose(torus.X, x_exact, atol=1e-12)


def test_slow_manifold_visualize_trajectories(clean_figures):
    model = slow_manifold()
    n_traj = 3
    n_int = 150
    x0 = np.array([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]])
    X = model.simulate(x0, n_int)
    t = model.dt * np.arange(n_int)

    model.visualize_trajectories(t, X, n_traj)

    assert len(plt.get_fignums()) == 1
    (ax,) = plt.gcf().axes
    assert ax.get_xlabel() == r"$t$"
    assert ax.get_ylabel() == r"$x_2$"
    # One line of x2 for each trajectory, cut at its first 100 samples.
    assert len(ax.lines) == n_traj
    for traj_idx, line in enumerate(ax.lines):
        np.testing.assert_allclose(line.get_xdata(), t[:100])
        np.testing.assert_allclose(line.get_ydata(), X[1, traj_idx::n_traj][:100])


def test_slow_manifold_visualize_state_space(clean_figures):
    model = slow_manifold()
    n_traj = 3
    n_int = 20
    x0 = np.array([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]])
    X, Y = model.collect_data_discrete(x0, n_int)

    model.visualize_state_space(X, Y, n_traj)

    assert len(plt.get_fignums()) == 1
    (ax,) = plt.gcf().axes
    assert ax.get_xlabel() == r"$x_1$"
    assert ax.get_ylabel() == r"$x_2$"
    assert len(ax.lines) == n_int * n_traj
    assert_draws_steps(ax, X, Y)
