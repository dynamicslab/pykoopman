# PyKoopman

[![Build](https://github.com/dynamicslab/pykoopman/actions/workflows/run-tests.yml/badge.svg)](https://github.com/dynamicslab/pykoopman/actions?query=workflow%3ATests) [![Docs](https://readthedocs.org/projects/pykoopman/badge/?version=master)](https://pykoopman.readthedocs.io/en/master/?badge=master) [![PyPI](https://badge.fury.io/py/pykoopman.svg)](https://badge.fury.io/py/pykoopman) [![Codecov](https://codecov.io/github/dynamicslab/pykoopman/coverage.svg)](https://app.codecov.io/gh/dynamicslab/pykoopman) [![JOSS](https://joss.theoj.org/papers/10.21105/joss.05881/status.svg)](https://doi.org/10.21105/joss.05881)

**PyKoopman** is a Python package for computing data-driven approximations to the Koopman operator.

## Data-driven approximation of Koopman operator

![Koopman Operator](https://raw.githubusercontent.com/dynamicslab/pykoopman/master/docs/JOSS/Fig1.png)

Given a nonlinear dynamical system,

$$x'(t) = f(x(t)),$$

the Koopman operator governs the temporal evolution of the measurement function.
Unfortunately, it is an infinite-dimensional linear operator. Most of the time, one has to
project the Koopman operator onto a finite-dimensional subspace that is spanned by user-defined/data-adaptive functions.

$$z = \Phi(x).$$

If the system state is also contained in such subspace, then effectively, the nonlinear dynamical system is (approximately)
linearized in a global sense.

The goal of data-driven approximation of Koopman operator is to find such a set of
functions that span such lifted space and the transition matrix associated with the
lifted system.

### Structure of PyKoopman

![PyKoopman Structure](https://raw.githubusercontent.com/dynamicslab/pykoopman/master/docs/JOSS/Fig2.png)

PyKoopman package is centered around the `Koopman` class and `KoopmanContinuous` class. It consists of two key components

* `observables`: a set of observables functions, which spans the subspace for projection.

* `regressor`: the optimization algorithm to find the best `fit` for the
  projection of Koopman operator.

After `Koopman`/`KoopmanContinuous` object has been created, it must be fit to data, similar to a `scikit-learn` model.
We design `PyKoopman` such that it is compatible to `scikit-learn` objects and methods as much as possible.


### Features implemented

- Observable library for lifting the state into the observable space

  - Identity (for DMD/DMDc or in case users want to compute observables themselves):
    `Identity`
  - Multivariate polynomials: `Polynomial`
  - Time delay coordinates: `TimeDelay`
  - Radial basis functions: `RadialBasisFunction`
  - Random Fourier features: `RandomFourierFeatures`
  - Custom library (defined by user-supplied functions): `CustomObservables`
  - Concatenation of observables: join them with `+`, as in `Identity() + Polynomial()`


- System identification method for performing regression

  - Dynamic mode decomposition: `PyDMDRegressor`
  - Dynamic mode decomposition with control: `DMDc`
  - Extended dynamic mode decomposition: `EDMD`
  - Extended dynamic mode decomposition with control: `EDMDc`
  - Measure-preserving extended dynamic mode decomposition: `MPEDMD`
  - Kernel dynamic mode decomposition: `KDMD`
  - Hankel Alternative View of Koopman Analysis: `HAVOK`
  - Neural Network DMD: `NNDMD`

- Sparse construction of Koopman invariant subspace

  - Multi-task learning based on linearity consistency

- Verification of computed Koopman spectra

  - Residual dynamic mode decomposition, with residuals of eigenpairs and
    pseudospectra: `resdmd`, `eigenpair_residuals`, `pseudospectrum` in `pykoopman.spectral`


### Examples

1. [Learning how to create observables](https://pykoopman.readthedocs.io/en/master/tutorial_compose_observables.html)

2. [Learning how to compute time derivatives](https://pykoopman.readthedocs.io/en/master/tutorial_compute_differentiation.html)

3. [Dynamic mode decomposition on two mixed spatial signals](https://pykoopman.readthedocs.io/en/master/tutorial_dmd_separating_two_mixed_signals_400d_system.html)

4. [Dynamic mode decomposition with control on a 2D linear system](https://pykoopman.readthedocs.io/en/master/tutorial_dmd_with_control_2d_system.html)

5. [Dynamic mode decomposition with control (DMDc) for a 128D system](https://pykoopman.readthedocs.io/en/master/tutorial_dmd_with_control_128d_system.html)

6. [Dynamic mode decomposition with control on a high-dimensional linear system](https://pykoopman.readthedocs.io/en/master/tutorial_linear_random_control_system.html)

7. [Successful examples of using Dynamic mode decomposition on PDE system](https://pykoopman.readthedocs.io/en/master/tutorial_dmd_succeeds_pde_examples.html)

8. [Unsuccessful examples of using Dynamic mode decomposition on PDE system](https://pykoopman.readthedocs.io/en/master/tutorial_dmd_failed_for_pde_examples.html)

9. [Extended DMD for Van Der Pol System](https://pykoopman.readthedocs.io/en/master/tutorial_koopman_edmd_with_rbf.html)

10. [Learning Koopman eigenfunctions on Slow manifold](https://pykoopman.readthedocs.io/en/master/tutorial_koopman_eigenfunction_model_slow_manifold.html)

11. [Comparing DMD and KDMD for Slow manifold dynamics](https://pykoopman.readthedocs.io/en/master/tutorial_koopman_kdmd_on_slow_manifold.html)

12. [Extended DMD with control for chaotic duffing oscillator](https://pykoopman.readthedocs.io/en/master/tutorial_koopman_edmdc_for_chaotic_duffing_oscillator.html)

13. [Extended DMD with control for Van der Pol oscillator](https://pykoopman.readthedocs.io/en/master/tutorial_koopman_edmdc_for_vdp_system.html)

14. [Hankel Alternative View of Koopman Operator for Lorenz System](https://pykoopman.readthedocs.io/en/master/tutorial_koopman_havok_3d_lorenz.html)

15. [Hankel DMD with control for Van der Pol Oscillator](https://pykoopman.readthedocs.io/en/master/tutorial_koopman_hankel_dmdc_for_vdp_system.html)

16. [Neural Network DMD on Slow Manifold](https://pykoopman.readthedocs.io/en/master/tutorial_koopman_nndmd_examples.html)

17. [EDMD and NNDMD for a simple linear system](https://pykoopman.readthedocs.io/en/master/tutorial_linear_system_koopman_eigenfunctions_with_edmd_and_nndmd.html)

18. [Sparsifying a minimal Koopman invariant subspace from EDMD for a simple linear system](https://pykoopman.readthedocs.io/en/master/tutorial_sparse_modes_selection_2d_linear_system.html)

19. [Which Koopman eigenvalues can be trusted? Residual DMD and measure-preserving EDMD](https://pykoopman.readthedocs.io/en/master/tutorial_koopman_resdmd_and_mpedmd.html)

## Installation

PyKoopman works with **Python 3.11** on Windows, macOS and Linux. Newer Python versions do not work, because PyKoopman needs scikit-learn 1.1.3 and PyTorch 2.1, which are not available for them. `python --version` shows which version you have.

### 1. Create an environment with Python 3.11

With conda:

```bash
conda create -n pykoopman python=3.11
conda activate pykoopman
```

Without conda, install Python 3.11 first, on Windows and macOS for example [3.11.9 from python.org](https://www.python.org/downloads/release/python-3119/). Then create and activate a virtual environment.

On macOS and Linux:

```bash
python3.11 -m venv pykoopman-env
source pykoopman-env/bin/activate
```

On Windows:

```bash
py -3.11 -m venv pykoopman-env
pykoopman-env\Scripts\activate
```

To use PyKoopman again later, activate the environment first (the second command above).

### 2a. To use PyKoopman in your own code: install the release from PyPI

```bash
pip install pykoopman
python -c "import pykoopman; print(pykoopman.__version__)"
```

The second command prints the version of PyKoopman, which should be 1.3.0 or newer. If it is older, run `pip install -U pykoopman` in an environment with Python 3.11.

### 2b. To run the tutorials or change the code: install from source

The tutorials are notebooks in this repository. Installing PyKoopman from the same copy keeps the notebooks and the package at the same version.

```bash
git clone https://github.com/dynamicslab/pykoopman
cd pykoopman
pip install -e . jupyter
jupyter lab
```

Then open a notebook in the folder `docs`. To get later changes, run `git pull` and then `pip install -e .` again in the folder `pykoopman`. If you do not have git, download [this ZIP file](https://github.com/dynamicslab/pykoopman/archive/refs/heads/master.zip) instead of the first command, unpack it and go to the folder `pykoopman-master`.

### Alternative: uv

[uv](https://docs.astral.sh/uv/) downloads Python 3.11 by itself, so you do not have to install it first. After [installing uv](https://docs.astral.sh/uv/getting-started/installation/), run these commands, which are the same on all systems:

```bash
mkdir koopman-work
cd koopman-work
uv venv --python 3.11
uv pip install pykoopman
uv run python -c "import pykoopman; print(pykoopman.__version__)"
```

For the tutorials, run `git clone https://github.com/dynamicslab/pykoopman` in this folder and use `uv pip install -e ./pykoopman jupyter` as the fourth command. In the folder `koopman-work`, put `uv run` in front of later commands, for example `uv run jupyter lab`.

### GPU support

On Linux with an x86-64 processor, pip installs PyTorch with CUDA 12.1, which can use an NVIDIA GPU. On Windows and macOS it installs the CPU version. For an NVIDIA GPU on Windows, run this command before step 2a or 2b (with uv, write `uv pip` instead of `pip`):

```bash
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
```

### If something goes wrong

| What you see | What to do |
|---|---|
| `Failed to build scikit-learn` or `No module named 'distutils'` | The environment does not use Python 3.11. Check with `python --version` and create the environment again with step 1. |
| `running scripts is disabled on this system` when you activate the environment in PowerShell | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, as the [Python documentation](https://docs.python.org/3/library/venv.html) explains, or use the Command Prompt. |

## Documentation
The documentation for PyKoopman is hosted on [Read the Docs](https://pykoopman.readthedocs.io/en/master/).

## Community guidelines

### Contributing code
We welcome contributions to PyKoopman. To contribute a new feature please submit a
pull request. To get started we recommend installing the packages in "developer mode"
via

```bash
python -m pip install -e ".[dev]"
```

The `dev` extra adds the test, documentation and notebook tools, so you can run the unit tests and format your code (`.[test]` is enough for the tests alone). With uv, `uv sync --python 3.11 --extra dev` sets up the same environment and `uv run pytest` runs the tests. To be accepted your code should conform to PEP8 and pass all unit tests. Code can be tested by invoking

```bash
pytest
```

We recommend using `pre-commit` to format your code. Once you have staged changes to commit

```bash
git add path/to/changed/file.py
```

you can run the following to automatically reformat your staged code

```bash
pre-commit run -a -v
```

Note that you will then need to re-stage any changes `pre-commit` made to your code.

### Reporting issues or bugs
If you find a bug in the code or want to request a new feature, please open an issue.

Known issues:

- PyKoopman works only with Python 3.11. See [Installation](#installation).

## Citing PyKoopman

```bibtex
@article{Pan2024, doi = {10.21105/joss.05881},
url = {https://doi.org/10.21105/joss.05881},
year = {2024},
publisher = {The Open Journal},
volume = {9},
number = {94},
pages = {5881},
author = {Shaowu Pan and Eurika Kaiser and Brian M. de Silva and J. Nathan Kutz and Steven L. Brunton},
title = {PyKoopman: A Python Package for Data-Driven Approximation of the Koopman Operator},
journal = {Journal of Open Source Software}}
```

## Related packages
* [PySINDy](https://github.com/dynamicslab/pysindy/) - A Python library for the Sparse Identification of Nonlinear Dynamical
  systems (SINDy) method introduced in Brunton et al. (2016a).
* [Deeptime](https://github.com/deeptime-ml/deeptime) - A Python library for the analysis of time series data with methods for dimension reduction, clustering, and Markov model estimation.
* [PyDMD](https://github.com/PyDMD/PyDMD) - A Python package using the Dynamic Mode Decomposition (DMD) for a data-driven model simplification based on spatiotemporal coherent structures. DMD is a great alternative to SINDy.
* [pykoop](https://github.com/decargroup/pykoop) - a Koopman operator identification library written in Python
* [DLKoopman](https://github.com/GaloisInc/dlkoopman) - a deep learning library for
  Koopman operator
