"""Fixtures of the core tests."""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import pytest
from obspy import read_events

from aseis.testing import make_synthetic_dataset


def _root_conftest():
    """``tests/conftest.py`` as a module of its own: ``import conftest``
    from a test here finds this file, not that one."""
    path = Path(__file__).resolve().parents[1] / "conftest.py"
    spec = importlib.util.spec_from_file_location("_aseis_tests_conftest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: The shared rules (``ASEIS_REQUIRE_REFERENCE``, the environment
#: switches), re-exported for the tests here and for those collected after
#: them (``from conftest import requires_reference``, ``env_flag``).
_root = _root_conftest()
requires_reference = _root.requires_reference
env_flag = _root.env_flag
require_reference = _root.require_reference


@pytest.fixture(scope="session")
def synthetic():
    """A small synthetic dataset (ObsPy catalog with picks, and stations)."""
    return make_synthetic_dataset(n_events=4, n_stations=6, seed=3)


@pytest.fixture(scope="session")
def example_catalog():
    """ObsPy's example catalog (origins, magnitudes, comments, creation info)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_events()
