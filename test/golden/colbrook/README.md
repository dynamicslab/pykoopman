# Reference data from Colbrook's MATLAB code

The files `reference_*.mat` hold inputs together with the output that the
official MATLAB routines of M. J. Colbrook gave for them.
`test/golden/test_colbrook_reference.py` feeds the stored inputs to pykoopman
and compares the results with the stored MATLAB output, so the tests need no
MATLAB.

## Reference code

The reference files are not part of this repository. They were fetched at the
commits below, and each file was checked against its git blob hash.

| File | Repository and commit | Git blob | License |
|---|---|---|---|
| `Koopman_algorithms/KoopPseudoSpecQR.m` | [MColbrook/spectralcomputations][book] at `8e7d5e469168b79eaae07c67f7a9ae7a8cb81470` | `4b3f93ec276dd09280d8c4936cfecb1d08a47bc9` | MIT |
| `Koopman_algorithms/KoopPseudoSpec.m` | same | `cda31b7623609eb2447014522b7abb18f3c54b6d` | MIT |
| `Koopman_algorithms/mpEDMDqr.m` | same | `a644baa50d9538e6132a21111ea94d519985121f` | MIT |
| `utils/parfor_progress.m` (progress display that the two pseudospectrum routines call) | same | `f55ca4bc94b27ac2074521d1da403b39203bf91d` | MIT |
| `chapter_11/damped_Duffing_oscillator_example.m` (source of three lines in `run_reference.m`; not run) | same | `e9b48e3d9e237d8a78fdeea6eedb0bcb1b5956fc` | MIT |
| `mpEDMD.m` | [MColbrook/Measure-preserving-Extended-Dynamic-Mode-Decomposition][mp] at `e473dee7b32d4e88a9e2cdec7ca5e3601482a551` | `46abd39e7b99186cc0ff46a6f3191f90198cea04` | BSD-2-Clause |

The reference run used MATLAB 24.2.0.2712019 (R2024b) on Windows 11, on
2026-12-06.

## Cases

`make_inputs.py` creates the inputs. Its only random ingredient is one seeded
sample, and it integrates with a fixed-step Runge-Kutta scheme, so the inputs
can be recreated.

| Case | System | Data | Dictionary | Weights |
|---|---|---|---|---|
| `duffing` | damped Duffing oscillator of the book example, time step 0.3 | 300 random states in [-1.5, 1.5]^2 | `pykoopman.observables.Polynomial(degree=4)`, 15 real functions | uniform, 1/300 |
| `pendulum` | nonlinear pendulum, time step 0.5 | 14 x 14 Gauss-Legendre grid on [-pi, pi] x [-2.5, 2.5] | exp(i k x1) exp(-(x2 - c)^2 / 2 + i c x2), 15 complex functions with a complex Gram matrix | Gauss-Legendre |
| `gauss_map` | F(x) = exp(-2 x^2) - 1 - exp(-2) on [-1, 0] | 60 Gauss-Legendre nodes | Legendre polynomials of degree 0 to 15 | Gauss-Legendre |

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

The `svd_rank` option of `MPEDMD` has no counterpart in `mpEDMDqr`, which
applies no truncation. With `svd_rank` the regressor projects the dictionary
onto leading singular directions of the weighted data and then runs the
routine that is compared here. The dictionaries of the three cases have full
rank, so keeping all directions (`svd_rank=-1` or `1.0`) only changes the
basis in which the algorithm works. The tests compare that code path with
`mpEDMDqr` through the operator on the full dictionary, the eigenvalues and
the eigenvectors. A truncation to fewer directions is not compared with
MATLAB. The unit tests in `test/regression/test_mpedmd.py` check it against
known answers and against `MPEDMD` without `svd_rank` on the projected
dictionary.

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

All three cases are well conditioned: the condition number of the weighted
dictionary matrix is at most 18. They do not show how the two codes compare
on ill-conditioned dictionaries.

## Agreement on the machine that produced the files

Largest differences between pykoopman (numpy 1.26.0, scipy 1.11.2) and MATLAB
over the three cases:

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
| EDMD eigenpair residuals, MATLAB's eigenvectors | 6e-16, relative | 1e-9 |
| eigenvalues and residuals from a fitted `Koopman` model | 4e-15 and 4e-14, relative | 1e-10 and 1e-9 |

One residual in `duffing`, that of the constant function with eigenvalue one,
is at rounding level (about 1e-15) in both codes and is compared absolutely.

## Recreating the files

    python make_inputs.py INPUTS
    matlab -wait -batch "addpath('THIS_FOLDER'); run_reference('REFERENCE', 'INPUTS', 'OUTPUTS')"

`REFERENCE` is a folder that holds the six reference files, `INPUTS` and
`OUTPUTS` are scratch folders, and `make_inputs.py` needs pykoopman to be
importable. Copy `OUTPUTS/reference_*.mat` into this folder afterwards.

[book]: https://github.com/MColbrook/spectralcomputations
[mp]: https://github.com/MColbrook/Measure-preserving-Extended-Dynamic-Mode-Decomposition
