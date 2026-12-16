"""Fixtures of the core tests."""

from __future__ import annotations

import warnings

import pytest
from obspy import read_events

from seis.examples import make_synthetic


@pytest.fixture(scope="session")
def small_synthetic():
    """A small synthetic dataset (ObsPy catalog with picks, and stations):
    four events, six stations."""
    return make_synthetic(n_events=4, n_stations=6, seed=3)


@pytest.fixture(scope="session")
def example_catalog():
    """ObsPy's example catalog (origins, magnitudes, comments, creation info)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_events()
