"""Check the matplotlib backend that the test suite runs on."""
from __future__ import annotations

import matplotlib


def test_suite_runs_on_agg_backend():
    # test/conftest.py locks the suite to the non-interactive Agg backend, so
    # that the figures of the plotting tests never open a GUI window (the
    # comment there gives the reason). Without that lock matplotlib picks an
    # interactive backend by itself on a desktop, TkAgg on Windows.
    assert matplotlib.get_backend().lower() == "agg"
