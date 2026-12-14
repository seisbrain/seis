"""Shared pytest fixtures."""

from __future__ import annotations

import os

import pytest

from aseis.core.programs import available_programs
from aseis.testing import make_synthetic_dataset


def require_reference() -> bool:
    """Whether a missing reference oracle must fail instead of skip."""
    return os.environ.get("ASEIS_REQUIRE_REFERENCE", "") not in ("", "0")


def requires_reference(*programs: str):
    """Skip a test unless the named original (reference) programs are built.

    With ``ASEIS_REQUIRE_REFERENCE=1`` a missing program fails at collection
    instead, so a CI job that is meant to compare against the originals
    cannot pass vacuously.
    """
    have = set(available_programs())
    missing = [p for p in programs if p not in have]
    if missing and require_reference():
        raise RuntimeError(
            "ASEIS_REQUIRE_REFERENCE is set but reference programs are "
            f"missing: {missing}"
        )
    return pytest.mark.skipif(
        bool(missing),
        reason=f"reference programs not built: {missing} "
        "(run scripts/build_reference.sh and set ASEIS_BIN_DIR)",
    )


@pytest.fixture(scope="session")
def synthetic():
    """A small synthetic dataset with known hypocenters and mechanisms."""
    return make_synthetic_dataset()
