"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

# The switch and reference rules live in tests/shared.py. This re-export
# stays until tests/nonlinloc imports them from shared (``from conftest
# import requires_reference``).
from shared import env_flag, require_reference, requires_reference  # noqa: F401

from aseis.testing import make_synthetic_dataset


@pytest.fixture(scope="session")
def synthetic():
    """A small synthetic dataset with known hypocenters and mechanisms."""
    return make_synthetic_dataset()
