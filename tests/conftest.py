"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from aseis.testing import make_synthetic_dataset


@pytest.fixture(scope="session")
def synthetic():
    """A small synthetic dataset with known hypocenters and mechanisms."""
    return make_synthetic_dataset()
