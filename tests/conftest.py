"""Shared pytest fixtures, and the ``--oracle`` switch.

The oracle tests (``tests/oracle_tests``) compare aseis with the original
programs. They are skipped unless pytest runs with ``--oracle``; then a
missing oracle (:func:`shared.missing_oracles`) fails the run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import shared

from aseis.testing import make_synthetic_dataset

TESTS = Path(__file__).resolve().parent
ORACLE_TESTS = TESTS / "oracle_tests"
ORACLE_SKIP = "oracle test (run pytest --oracle)"

# The oracle tests import the helper modules of the program directories
# (``from hash_helpers import ...``), whose names are unique
# (core/test_test_layout.py). Appended, so that they shadow nothing.
for _directory in sorted(TESTS.iterdir()):
    if (
        _directory.is_dir()
        and _directory.name not in ("__pycache__", "oracle_tests")
        and not _directory.name.startswith(".")
        and str(_directory) not in sys.path
    ):
        sys.path.append(str(_directory))


def pytest_addoption(parser):
    parser.addoption(
        "--oracle",
        action="store_true",
        default=False,
        help="run the oracle tests (tests/oracle_tests) against the original "
        "programs; a missing oracle fails the run instead of skipping",
    )


def pytest_configure(config):
    shared.ORACLE = config.getoption("oracle")
    config.addinivalue_line(
        "markers",
        "oracle(*names): the oracles a test compares with (shared.requires_reference)",
    )


@pytest.hookimpl(trylast=True)  # after -k, -m and --deselect
def pytest_collection_modifyitems(config, items):
    # A skipif placed first: pytest evaluates skipif before skip, so the
    # test's own skipif conditions would name the reason otherwise.
    skip = pytest.mark.skipif(True, reason=ORACLE_SKIP)
    needed = set()
    for item in items:
        names = {n for mark in item.iter_markers("oracle") for n in mark.args}
        if ORACLE_TESTS not in item.path.parents:
            if names:
                raise pytest.UsageError(
                    f"{item.nodeid} needs oracles {sorted(names)}: move it to "
                    "tests/oracle_tests"
                )
        elif shared.ORACLE:
            needed |= names
        else:
            item.add_marker(skip, append=False)
    missing = shared.missing_oracles(needed)
    if missing:
        raise pytest.UsageError(
            "--oracle: the selected oracle tests need oracles that are missing:\n"
            + "\n".join(f"- {m}" for m in missing)
        )


@pytest.fixture(scope="session")
def synthetic():
    """A small synthetic dataset with known hypocenters and mechanisms."""
    return make_synthetic_dataset()
