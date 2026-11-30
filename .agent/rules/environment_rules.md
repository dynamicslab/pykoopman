---
trigger: always_on
description: Strict environment and dependency rules for PyKoopman development (Python 3.11, uv, pinned numpy/sklearn).
---

# PyKoopman Project Rules

## 1. Environment Management
- **Tooling**: ALWAYS use **`uv`** for Python environment management.
- **Python Version**: Target **Python 3.11**.
  - `uv sync --python 3.11 --extra dev` creates `.venv` with pykoopman and its test, docs and notebook tools, and removes packages left over from older layouts (such as `pytest-lazy-fixture`).
  - `uv pip install -e .` installs only the runtime dependencies.

## 2. Dependency Management (CRITICAL)
- **Runtime vs tooling**: `[project].dependencies` lists only what `import pykoopman` needs. Test, docs, lint and notebook tools belong in `[project.optional-dependencies]` (`test`, `docs`, `dev`), and `test/test_package.py` enforces this.
- **Strict Pinning**:
  - `numpy`: **`>= 1.20, <= 1.26`** (STRICTLY 1.x series. Numpy 2.0+ is incompatible).
  - `scikit-learn`: **`== 1.1.3`** (Strict pin required).
  - `scipy`: **`> 1.6.0, <= 1.11.2`**.
  - `pydmd`: **`> 0.4, <= 2025.8.1`**. `PyDMDRegressor` reads private pydmd attributes, so raise the cap only after running the test suite on the newer release. CI tests only the oldest and the newest admitted release, so replace the newest entry of the `pydmd-version` matrix in `.github/workflows/run-tests.yml` and of `PYDMD_TESTED` in `test/test_package.py` with the new release. `test/test_package.py` fails if the cap differs from the newest entry of `PYDMD_TESTED`.
  - `setuptools`: **`< 82`** while `lightning` < 2.4 or `torch` < 2.2 is pinned (setuptools 82 removed `pkg_resources`, which lightning 2.0 to 2.3 import at import time and torch 2.1 imports in `torch.utils.cpp_extension`).
- **GPU Support**: Use `uv` PyTorch integration guide. Do not rely on default resolution.

## 3. Testing
- Unit Tests: `uv run pytest` after the `uv sync` above. The `test` extra provides pytest, pytest-cov and pytest-lazy-fixtures (`from pytest_lazy_fixtures import lf`). Do not reintroduce `pytest-lazy-fixture`, which breaks test collection on pytest 8 and newer. `pyproject.toml` also disables it with `-p no:lazy-fixture` in case an old environment still has it.
- Notebooks: `uv run --with papermill papermill docs/<notebook>.ipynb nul` (papermill is not a project dependency; avoid `jupyter_contrib_nbextensions`).

## 4. Configuration Consistency
- Updates to Python version must be applied atomically across:
  - `pyproject.toml`
  - `README.md` (formerly README.rst)
  - `.readthedocs.yaml`
  - `.github/workflows/*.yml`

## 5. GitHub Actions Workflows
- **Runner**: Use **`ubuntu-24.04`** (required for compatibility).
- **Python Setup**:
  - Use `actions/setup-python@v3`.
  - **CRITICAL**: `python-version` must be specified as a **number** (e.g., `3.11`), **NOT a string** (e.g., `"3.11"`). This is critical for the release workflow.
- **Triggering**:
  - Release workflow uses `workflow_dispatch` (manual only) to prevent accidental releases.
  - Test workflows use standard triggers (`push`, `pull_request`).

## 6. ReadTheDocs Configuration
- **Python Install**: Install the package with the `docs` extra through `extra_requirements: [docs]` under `python.install` in `.readthedocs.yaml`. Do not write `path: .[docs]`, which Read the Docs rejects.
- **Sphinx Extensions**: Use `nbsphinx` for notebooks. **Do NOT use** `sphinx-nbexamples` (incompatible with Python 3.11+).
- **OS**: `ubuntu-22.04` is acceptable for RTD builds.

## 7. Documentation
- **README Format**: Use Markdown (`README.md`), not RST.
- **Version Bumps**: Update version in `pyproject.toml` only; build artifacts auto-update.

## 8. Testing Best Practices (Update 2026-01)
- **Matplotlib**: `test/conftest.py` locks the whole suite to the non-interactive Agg backend with `matplotlib.use("Agg")`, which overrides `MPLBACKEND` and `matplotlibrc`, and `test/test_matplotlib_backend.py` checks it. Tests MUST NOT select another backend. Mocking `plt.show()` alone is not enough: under an interactive backend every `plt.figure()` still opens a GUI window. With TkAgg on Windows and pytest's default output capture, the start-up of a later Tk window can then fail, in a plotting test that varies from run to run (`_tkinter.TclError: Can't find a usable init.tcl` or `tk.tcl`), because pytest replaces the handles behind stdout and stderr around each test phase and Tcl 8.6.12 refuses a script library file that receives a handle value it still holds for one of its standard channels.
  - *Note*: The plotting helpers of `torus_dynamics` (`viz_setup`, `viz_torus`, `viz_all_modes`) are tested in `test/common/test_examples.py` and run under the Agg lock; they are not skipped. A plotting test should assert on what the helper creates (the returned `Figure`, its axes and artists, or the calls to `plt.show`) and close its figures afterwards.
- **Coverage & Extensions**: Be cautious when running full coverage (`--cov`) if the environment includes conflicting C-extensions (e.g., `PyO3` via `pydantic`/`fastapi`). Targeted coverage runs (e.g., `pytest test/common --cov=pykoopman.common`) are more stable.
- **Input Validation**: `pykoopman` classes (e.g., `forced_duffing`, `slow_manifold`) often require strict input shapes (e.g., `(n_states, n_traj)`). Always verify array dimensions in tests to avoid `IndexError`.

## 9. Code Quality & Pre-commit
- **Line Length**: Strict **88 character** limit (enforced by `flake8`/`black`). Ensure comments and code do not exceed this.
- **Unused Imports**: Remove all unused imports. `flake8` will fail commits if any are present (e.g., `F401`).
- **Variable Usage**: Remove unused variables (e.g., `F841`). Do not assign variables if they are not used (use `_` or remove assignment).
