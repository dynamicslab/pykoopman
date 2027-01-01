PyKoopman
=========

**PyKoopman** is a Python package for computing data-driven approximations to the
Koopman operator, the infinite-dimensional linear operator that governs how
measurement functions of a nonlinear dynamical system evolve in time. A model
combines *observables*, a set of functions that spans a finite-dimensional
subspace, with a *regressor*, which finds the best fit of the operator on that
subspace. As with a scikit-learn model, you create a ``Koopman`` or
``KoopmanContinuous`` object and fit it to data.

The source code is on `GitHub <https://github.com/dynamicslab/pykoopman>`__, and
the releases are on `PyPI <https://pypi.org/project/pykoopman/>`__.

Installation
------------

PyKoopman works only with Python 3.11. In an environment with this version, run

.. code-block:: bash

    pip install pykoopman

The `installation section of the README
<https://github.com/dynamicslab/pykoopman#installation>`__ explains how to create
such an environment, how to install from source to run the tutorials, and what to
do if something goes wrong.

Citing PyKoopman
----------------

If you use PyKoopman in your work, please cite the `paper in the Journal of Open
Source Software <https://doi.org/10.21105/joss.05881>`__:

.. code-block:: bibtex

    @article{Pan2024,
      author = {Shaowu Pan and Eurika Kaiser and Brian M. de Silva and
                J. Nathan Kutz and Steven L. Brunton},
      title = {PyKoopman: A Python Package for Data-Driven Approximation
               of the Koopman Operator},
      journal = {Journal of Open Source Software},
      publisher = {The Open Journal},
      year = {2024},
      volume = {9},
      number = {94},
      pages = {5881},
      doi = {10.21105/joss.05881},
      url = {https://doi.org/10.21105/joss.05881}
    }

.. toctree::
    :maxdepth: 0
    :caption: Tutorials
    :glob:

    tutorial_compose_observables
    tutorial_compute_differentiation
    tutorial_dmd_separating_two_mixed_signals_400d_system
    tutorial_dmd_with_control_2d_system
    tutorial_dmd_with_control_128d_system
    tutorial_linear_random_control_system
    tutorial_dmd_succeeds_pde_examples
    tutorial_dmd_failed_for_pde_examples
    tutorial_koopman_edmd_with_rbf
    tutorial_koopman_eigenfunction_model_slow_manifold
    tutorial_koopman_kdmd_on_slow_manifold
    tutorial_koopman_edmdc_for_chaotic_duffing_oscillator
    tutorial_koopman_edmdc_for_vdp_system
    tutorial_koopman_havok_3d_lorenz
    tutorial_koopman_hankel_dmdc_for_vdp_system
    tutorial_koopman_nndmd_examples
    tutorial_linear_system_koopman_eigenfunctions_with_edmd_and_nndmd
    tutorial_sparse_modes_selection_2d_linear_system
    tutorial_koopman_resdmd_and_mpedmd

.. toctree::
    :maxdepth: 4
    :caption: User Guide

    API Documentation <api/pykoopman>

.. toctree::
    :maxdepth: 1
    :caption: Useful links

    PyKoopman @ PyPI <https://pypi.org/project/pykoopman/>
    Issue Tracker <https://github.com/dynamicslab/pykoopman/issues>
