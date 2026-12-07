# Reference data from Colbrook's MATLAB code

The files `reference_*.mat` hold inputs together with the output that the
official MATLAB routines of M. J. Colbrook gave for them. The files
`truncated_*.mat` hold the output of the official mpEDMD routines for the same
inputs after the dictionary was projected onto leading singular directions.
For the Lorenz case, which has the size of the official example, the files
hold an observable along a trajectory and compact output, and the tests build
the dictionary of 10^4 x 500 values themselves.
`test/golden/test_colbrook_reference.py` feeds the stored inputs to pykoopman
and compares the results with the stored MATLAB output, so the tests need no
MATLAB.

## Reference code

The reference files are not part of this repository. The first six were
fetched at the commits below, and each of them was checked against its git
blob hash, again before the runs for the truncated cases and for the Lorenz
case. The last two were read online.

| File | Repository and commit | Git blob | License |
|---|---|---|---|
| `Koopman_algorithms/KoopPseudoSpecQR.m` | [MColbrook/spectralcomputations][book] at `8e7d5e469168b79eaae07c67f7a9ae7a8cb81470` | `4b3f93ec276dd09280d8c4936cfecb1d08a47bc9` | MIT |
| `Koopman_algorithms/KoopPseudoSpec.m` | same | `cda31b7623609eb2447014522b7abb18f3c54b6d` | MIT |
| `Koopman_algorithms/mpEDMDqr.m` | same | `a644baa50d9538e6132a21111ea94d519985121f` | MIT |
| `utils/parfor_progress.m` (progress display that the two pseudospectrum routines call) | same | `f55ca4bc94b27ac2074521d1da403b39203bf91d` | MIT |
| `chapter_11/damped_Duffing_oscillator_example.m` (source of three lines in `run_reference.m`; not run) | same | `e9b48e3d9e237d8a78fdeea6eedb0bcb1b5956fc` | MIT |
| `mpEDMD.m` | [MColbrook/Measure-preserving-Extended-Dynamic-Mode-Decomposition][mp] at `e473dee7b32d4e88a9e2cdec7ca5e3601482a551` | `46abd39e7b99186cc0ff46a6f3191f90198cea04` | BSD-2-Clause |
| `mpEDMD_turbulent_flow.m` (model for the projection in `run_truncated_reference.m`; read online, neither fetched nor run) | same | `620d891fb53c1c35e9e24080db9091717ded8fef` | BSD-2-Clause |
| `Lorenz_simple_example.m` (setting of the Lorenz case; read online, neither fetched nor run) | same | `4c0b4cc0f8ec8d16e234520334c24c3e9b3eedce` | BSD-2-Clause |

The reference runs used MATLAB 24.2.0.2712019 (R2024b) on Windows 11, on
2026-12-06 for the first three cases and on 2026-12-07 for the Lorenz case.

## Cases

`make_inputs.py` creates the inputs. Its random ingredients are seeded, and it
integrates with a fixed-step Runge-Kutta scheme, so the inputs can be
recreated.

| Case | System | Data | Dictionary | Weights |
|---|---|---|---|---|
| `duffing` | damped Duffing oscillator of the book example, time step 0.3 | 300 random states in [-1.5, 1.5]^2 | `pykoopman.observables.Polynomial(degree=4)`, 15 real functions | uniform, 1/300 |
| `pendulum` | nonlinear pendulum, time step 0.5 | 14 x 14 Gauss-Legendre grid on [-pi, pi] x [-2.5, 2.5] | exp(i k x1) exp(-(x2 - c)^2 / 2 + i c x2), 15 complex functions with a complex Gram matrix | Gauss-Legendre |
| `gauss_map` | F(x) = exp(-2 x^2) - 1 - exp(-2) on [-1, 0] | 60 Gauss-Legendre nodes | Legendre polynomials of degree 0 to 15 | Gauss-Legendre |
| `lorenz` | Lorenz system with sigma = 10, beta = 8/3, rho = 28, time step 0.1 | one trajectory on the attractor, 10^4 snapshot pairs | 500 delays of the observable g = tanh((x y - 3 z) / 5), real | uniform, 1/10^4 |

The Lorenz case has the setting and the size of `Lorenz_simple_example.m`:
the same observable, time step, number of delays and number of snapshot
pairs, and the same routine, `mpEDMDqr`. Two things differ. The trajectory
comes from the Runge-Kutta scheme of `make_inputs.py` with the step 0.001,
started at (1, 1, 1) with the first 100 time units discarded, and not from
`ode45` with a random initial state, so it is another trajectory on the same
attractor. And the reference file stores the observable along the trajectory
(`g`, 10500 values) in place of the two dictionary matrices, which hold 10^4
x 500 values each. `run_lorenz_reference.m` and the tests build them from `g`:
column j holds g at the snapshots m + j, and the second matrix is one step
later.

## What MATLAB computed

`run_reference.m` stores, for every case and next to the inputs:

- `G`, `A`, `L`: the matrices `PX'*W*PX`, `PX'*W*PY` and `PY'*W*PY`, formed in
  the script by their definition;
- `RES_qr`, `RES2_qr`, `V2_qr`: output of `KoopPseudoSpecQR` at `z_pts` and at
  `z_pts2`;
- `RES_gal`, `RES2_gal`, `V2_gal`: output of `KoopPseudoSpec`;
- `RES_qr_dense_sq`, `RES_gal_dense_sq`: smallest eigenvalues, from the dense
  solver `eig`, of the matrices that the two routines pass to `eigs`;
- `mpK`, `mpV`, `mpLAM`: output of `mpEDMDqr`; `mpK_gram`, `mpV_gram`,
  `mpLAM_gram`: output of `mpEDMD`;
- `matlab_version`.

For `duffing`, whose weights are uniform, it also stores `K`, `V`, `LAM` and
`R` from the three lines with which the book example computes EDMD eigenpairs
and their residuals:

    K = PX\PY;
    [V,LAM] = eig(K,'vector');
    R = vecnorm(PY*V-PX*V*diag(LAM))./vecnorm(PX*V);

`run_truncated_reference.m` reads `PX`, `PY` and `W` from `reference_<case>.mat`
and stores in `truncated_<case>.mat`:

- `rank`: the number of retained directions, which is 5 for `duffing` and
  `pendulum` and 8 for `gauss_map`;
- `S`, `V`: all singular values of `sqrt(W) .* PX`, and the `rank` leading right
  singular vectors;
- `G`, `A`: the matrices `PXr'*W*PXr` and `PXr'*W*PYr` of the projected
  dictionary `PXr = PX*V`, `PYr = PY*V`, formed in the script by their
  definition;
- `mpK`, `mpV`, `mpLAM`: output of `mpEDMDqr(PXr, PYr, W)`; `mpK_gram`,
  `mpV_gram`, `mpLAM_gram`: output of `mpEDMD(G, A)`;
- `matlab_version`.

The ranks sit at gaps of the singular values, which amount to 31, 20 and 1.6
percent of the largest singular value, so that the retained directions do not
depend on rounding. The singular values of `pendulum` come in three groups of
five that agree to about 1e-8, which leaves 5 and 10 as the only ranks at
which a truncation of that case is well defined.

`run_lorenz_reference.m` reads `inputs_lorenz.mat`, builds the delay
dictionary and stores in `reference_lorenz.mat`, next to the inputs (`g`,
`n_delays`, `n_pairs`, `dt`, `rank`, `probe`, `z_pts`):

- `mpLAM`: the 500 eigenvalues from `mpEDMDqr(PX, PY, 1/M)`;
- `mpK_probe`: the matrix `mpK` of that routine times the four vectors in
  `probe`. The matrix itself, 500 x 500, is not stored;
- `MU`: the weights of the spectral measure of g at the eigenvalues,
  `abs(mpV'*G(:,1)).^2` with `G = PX'*PX/M`. This is the quantity that the
  official example plots as a distribution function;
- `R`: the residuals of the 500 eigenpairs of mpEDMD, from the residual line
  of the book example quoted above;
- `mpLAM_gram`, `mpK_gram_probe`, `MU_gram`: the same from `mpEDMD(G, A)`;
- `RES_qr`, `RES_qr_dense_sq`: output of `KoopPseudoSpecQR` at the six points
  in `z_pts`, and the dense eigenvalues behind it;
- `matlab_version`.

It stores in `truncated_lorenz.mat` what `run_truncated_reference.m` stores
for the other cases, for 15 directions. The singular values of the delay
dictionary come in pairs, and the gap after the fifteenth is 2.0 percent of
the largest one. The script also writes `lorenz_full_matrices.mat` with the
complete matrices `mpK` and `mpV` of both routines. That file has 11 MB and
is not stored here. It served one comparison on the machine of the run,
which is reported below.

## What is compared, and what is not

- `pykoopman.spectral.pseudospectrum` against `KoopPseudoSpecQR`, and
  `pseudospectrum_from_matrices` against `KoopPseudoSpec`: squared residuals
  at 100 points and pseudoeigenfunctions at a few points, the latter up to a
  factor of modulus one.
- `pykoopman.regression.MPEDMD` against `mpEDMDqr` and `mpEDMD`: the matrix,
  the eigenvalues as sets, and the eigenvectors, paired by eigenvalue, up to
  a factor of modulus one.
- `pykoopman.spectral.eigenpair_residuals` against `R`, with MATLAB's `V` and
  `LAM` as input, and `resdmd` on a fitted `Koopman` model with the `EDMD`
  regressor against `LAM` and `R` as matched sets.
- `galerkin_matrices` against `G`, `A`, `L`. These come from the definition
  written in `run_reference.m`, not from a reference routine.

The EDMD matrix `K` is stored for reference and is not compared.

The reference has no routine and no example for eigenpair residuals with
non-uniform weights, so that case is not compared with MATLAB. It is covered
by the unit tests in `test/spectral`.

The `svd_rank` option of `MPEDMD` has no counterpart in the reference
routines, which apply no truncation. With `svd_rank` the regressor projects
the dictionary onto leading singular directions of the weighted data and then
runs the routine that is compared above. Three comparisons cover this code
path. All of them use quantities that do not depend on the basis that a
singular value decomposition returns for the retained directions.

- All directions kept (`svd_rank=-1` or `1.0`). The dictionaries of the three
  cases have full rank, so the projection only changes the basis in which the
  algorithm works. The operator on the full dictionary, the eigenvalues and
  the eigenvectors are compared with the output of `mpEDMDqr` in
  `reference_<case>.mat`.
- A rank-deficient dictionary (`svd_rank=-1`). The tests append three linear
  combinations of the dictionary functions, which leaves the span unchanged.
  The eigenvalues, the eigenvectors and the operator are compared with the
  same output of `mpEDMDqr`, which belongs to the independent functions.
- Fewer directions than the rank (`svd_rank=5` or `8`). `MPEDMD` is compared
  with `truncated_<case>.mat`: the projector onto the retained directions,
  the operator on the full dictionary, the eigenvalues and the eigenvectors,
  against both `mpEDMDqr` and `mpEDMD`. On `duffing`, a `Koopman` model with
  `Polynomial(degree=4)` is compared as well, including its one-step
  prediction.

The third comparison has limits. Only the two mpEDMD routines are official
there. The projection in `run_truncated_reference.m` was written for this
repository after lines 21 to 23 of `mpEDMD_turbulent_flow.m`. Those lines
treat equally weighted snapshots, and for `duffing`, whose weights are 1/M,
the script computes what they compute. For `pendulum` and `gauss_map` the
script scales the rows by `sqrt(W)` before the singular value decomposition,
as `mpEDMDqr` does before its QR factorization. This use of the weights is
our choice and is not taken from the reference. An integer is the only form
of `svd_rank` that is compared with MATLAB. The share of the energy and the
optimal hard threshold follow pydmd, and the unit tests in
`test/regression/test_mpedmd.py` cover them, together with known answers for
dictionaries that are rank deficient on the data.

On the Lorenz case the tests compare, at the size of the official example:

- `MPEDMD` against `mpEDMDqr` and `mpEDMD`: the 500 eigenvalues as sets, the
  matrix through its action on the probe vectors, and the spectral measure of
  g. The tests compute its weights from the eigenvectors that pykoopman
  returns, since pykoopman has no function for spectral measures.
- A `Koopman` model with `TimeDelay(delay=1, n_delays=499)` observables and
  `MPEDMD`, fitted to the series `g`: the matrix, the eigenvalues, the
  residuals of `resdmd` against `R`, and the spectral measure. `TimeDelay`
  orders the delays from the latest value to the earliest, so the tests
  reverse the order of the dictionary.
- `pseudospectrum` against `KoopPseudoSpecQR` at six points.
- `MPEDMD(svd_rank=15)` against `truncated_lorenz.mat`, as for the other
  cases. The weights are 1/M here, so the projection is the one of
  `mpEDMD_turbulent_flow.m` itself.

The Lorenz case has limits as well. The trajectory is not the one of the
official script, as said above. The data are real and equally weighted, so
the case cannot detect a wrong conjugation or a wrong use of the weights:
hand-made mutants of these two kinds pass its tests, and `pendulum` and
`gauss_map` cover them. The squared residual at z = 1 is 1.1e-7, where both
codes are accurate to about 1e-15 absolutely and therefore to about 1e-8
relatively.

The port differs from the reference on purpose in these places:

- It uses a dense Hermitian eigensolver, on the symmetrized matrix, where the
  reference calls `eigs`. On these cases `eigs` and MATLAB's own dense solver
  differ by at most 1.4e-14 in the squared residual.
- It returns zero where rounding makes the smallest eigenvalue negative, for
  which MATLAB returns an imaginary number.
- `pseudospectrum`, and `MPEDMD` unless `svd_rank` is set, reject a dictionary
  that is rank deficient on the data, and fewer snapshot pairs than functions,
  with an error.
- `pseudospectrum_from_matrices` rescales `G` to a unit diagonal before it
  regularizes, so that the result does not depend on the scaling of the
  dictionary, and it rejects a numerically singular `G` with an error. The
  rescaling moves the regularization slightly, which is why this routine
  agrees with `KoopPseudoSpec` to 6e-13 and not to 1e-14.
- Weights default to 1/M for M snapshot pairs, the choice of the reference
  examples for equally weighted data.

All four cases are well conditioned: the condition number of the weighted
dictionary matrix is at most 18 for the first three and 26 for `lorenz`. They
do not show how the two codes compare on ill-conditioned dictionaries.

## Agreement on the machine that produced the files

Largest differences between pykoopman (numpy 1.26.0, scipy 1.11.2) and MATLAB
over the first three cases:

| Quantity | Largest difference | Tolerance in the tests |
|---|---|---|
| `G`, `A`, `L` | 5e-16, relative | 1e-12 |
| squared residuals, `pseudospectrum` against `KoopPseudoSpecQR`, for residuals between 0.016 and 1.5 | 7e-15, absolute | 1e-9 relative plus 1e-12 times the norm of the matrix |
| squared residuals, `pseudospectrum_from_matrices` against `KoopPseudoSpec` | 6e-13, absolute | the same |
| pseudoeigenfunctions | 9e-16 and 4e-13 for the two routines, in 1 - overlap | 1e-9 |
| mpEDMD matrix against `mpEDMDqr` | 1.4e-14, relative | 1e-10 |
| mpEDMD matrix against `mpEDMD` | 9.5e-14, relative | 1e-9 |
| mpEDMD eigenvalues | 9e-15 and 5e-14 for the two routines | 1e-10 and 1e-9 |
| mpEDMD eigenvectors | 2e-15 and 9e-15 for the two routines, in 1 - overlap | 1e-9 and 1e-8 |
| mpEDMD with all directions kept (`svd_rank=-1`) against `mpEDMDqr` | 1.1e-13 for the matrix, 5.2e-14 for the eigenvalues, 3.9e-15 in 1 - overlap | 1e-10, 1e-10 and 1e-9 |
| mpEDMD on a redundant dictionary (`svd_rank=-1`) against `mpEDMDqr` | 6.5e-14 for the matrix, 3.1e-14 for the eigenvalues, 3.6e-15 in 1 - overlap | 1e-10, 1e-10 and 1e-9 |
| mpEDMD with 5 or 8 directions against `mpEDMDqr` on the projected dictionary | 1.1e-14 for the projector, 1.2e-14 for the matrix, 4.0e-15 for the eigenvalues, 8.9e-16 in 1 - overlap | 1e-10, 1e-10, 1e-10 and 1e-9 |
| the same against `mpEDMD` | 1.3e-14 for the matrix, 4.4e-15 for the eigenvalues, 1.3e-15 in 1 - overlap | 1e-9, 1e-9 and 1e-8 |
| `Koopman` model with 5 directions on `duffing` | 1.6e-15 for the matrix, relative, and 7.5e-15 for the predicted state, absolute | 1e-10 |
| EDMD eigenpair residuals, MATLAB's eigenvectors | 6e-16, relative | 1e-9 |
| eigenvalues and residuals from a fitted `Koopman` model | 4e-15 and 4e-14, relative | 1e-10 and 1e-9 |

One residual in `duffing`, that of the constant function with eigenvalue one,
is at rounding level (about 1e-15) in both codes and is compared absolutely.

Differences on the Lorenz case, the same with pydmd 0.4.1 and 2025.8.1:

| Quantity | Difference | Tolerance in the tests |
|---|---|---|
| eigenvalues against `mpEDMDqr` and `mpEDMD` | 2.3e-14 and 2.2e-14 | 1e-10 and 1e-9 |
| mpEDMD matrix on the probe vectors | 7.8e-15 and 1.8e-14, relative | 1e-10 and 1e-9 |
| spectral measure of g | 2.7e-14 and 2.4e-14 of its mass | 1e-9 and 1e-8 |
| `Koopman` model with `TimeDelay` | 8.3e-15 for the matrix, 2.3e-14 for the eigenvalues, 1.5e-12 for the residuals, relative, and 2.6e-14 of the mass for the measure | 1e-10, 1e-10, 1e-9 and 1e-9 |
| squared residuals of the pseudospectrum, for residuals between 3.3e-4 and 0.5 | 3.0e-15 against `KoopPseudoSpecQR` and 4.2e-15 against the dense eigenvalues, absolute | 1e-9 relative plus 1e-11 |
| 15 directions against `mpEDMDqr` | 3.7e-15 for the projector, 3.9e-15 for the matrix, 2.2e-15 for the eigenvalues, 1.8e-15 in 1 - overlap | 1e-10, 1e-10, 1e-10 and 1e-9 |
| the same against `mpEDMD` | 4.5e-15 for the matrix, 3.5e-15 for the eigenvalues, 2.2e-15 in 1 - overlap | 1e-9, 1e-9 and 1e-8 |
| complete matrices, measured once and not stored | 7.3e-15 for `mpK`, relative, and 1.7e-14 in 1 - overlap for the 500 eigenvectors | no test |

## Recreating the files

    python make_inputs.py INPUTS
    matlab -wait -batch "addpath('THIS_FOLDER'); run_reference('REFERENCE', 'INPUTS', 'OUTPUTS')"

`REFERENCE` is a folder that holds the first six files of the table above,
`INPUTS` and `OUTPUTS` are scratch folders, and `make_inputs.py` needs
pykoopman to be importable. Copy `OUTPUTS/reference_*.mat` into this folder
afterwards. The truncated cases read their inputs from those copies:

    matlab -wait -batch "addpath('THIS_FOLDER'); run_truncated_reference('REFERENCE', 'THIS_FOLDER', 'OUTPUTS')"

Copy `OUTPUTS/truncated_*.mat` into this folder afterwards. The Lorenz case
has its own script, which reads `INPUTS/inputs_lorenz.mat`:

    matlab -wait -batch "addpath('THIS_FOLDER'); run_lorenz_reference('REFERENCE', 'INPUTS', 'OUTPUTS')"

Copy `OUTPUTS/reference_lorenz.mat` and `OUTPUTS/truncated_lorenz.mat` into
this folder afterwards, and leave `OUTPUTS/lorenz_full_matrices.mat` out.

[book]: https://github.com/MColbrook/spectralcomputations
[mp]: https://github.com/MColbrook/Measure-preserving-Extended-Dynamic-Mode-Decomposition
