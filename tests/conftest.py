"""Shared pytest fixtures."""

from __future__ import annotations

import os

import pytest

from aseis.core.programs import available_programs
from aseis.testing import make_synthetic_dataset

_OFF = ("", "0", "false", "no", "off")
_ON = ("1", "true", "yes", "on")


def env_flag(name: str) -> bool:
    """
    Whether the environment switch ``name`` (``ASEIS_REQUIRE_REFERENCE``,
    ``ASEIS_SLOW_TESTS``, ...) is on. One rule for every switch, the same
    as ``aseis_core::env::flag`` in Rust: off when unset, empty, ``0``,
    ``false``, ``no`` or ``off``; on for ``1``, ``true``, ``yes`` or ``on``
    (case-insensitive, surrounding ASCII whitespace ignored); any other value
    raises ``ValueError``, so a misspelled switch cannot silently skip.
    """
    value = os.environ.get(name, "").strip(" \t\n\x0c\r").lower()
    if value in _OFF:
        return False
    if value in _ON:
        return True
    raise ValueError(
        f"{name}={os.environ[name]!r} is neither on (1, true, yes, on) nor "
        "off (unset, empty, 0, false, no, off)"
    )


def require_reference() -> bool:
    """Whether a missing reference oracle must fail instead of skip."""
    return env_flag("ASEIS_REQUIRE_REFERENCE")


def requires_reference(*programs: str):
    """Skip a test unless the named original (reference) programs are built.

    With ``ASEIS_REQUIRE_REFERENCE`` on (:func:`env_flag`) a missing program
    fails at collection instead, so a CI job that is meant to compare
    against the originals cannot pass vacuously.
    """
    required = require_reference()  # (read first: a bad value always fails)
    have = set(available_programs())
    missing = [p for p in programs if p not in have]
    if missing and required:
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
