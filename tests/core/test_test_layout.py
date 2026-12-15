"""
The file names of the test suite. Test directories have no ``__init__.py``
(pytest imports each module by its basename, "rootdir/prepend" mode), so
two modules of one basename anywhere under ``tests/`` fail collection with
an import mismatch. The names are therefore unique by construction:

- a test module in a program directory (every directory but ``tests/core``
  and ``tests/oracle_tests``) is ``test_<directory>_*.py``;
- a test module in ``tests/oracle_tests`` is ``test_<directory>.py``, the
  oracle tests of a program directory;
- a helper module there is ``<prefix>_helpers.py``, its prefix the
  directory name or one of :data:`HELPER_PREFIXES`;
- ``conftest.py`` is the only name that may repeat.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path, PurePosixPath

import pytest

TESTS = Path(__file__).resolve().parents[1]

#: Directories whose modules need no program prefix.
SHARED_DIRECTORIES = {"core"}

#: The directory of the oracle tests, one module per program directory.
ORACLE = "oracle_tests"

#: Other prefixes of helper modules, per directory.
HELPER_PREFIXES = {"inventory": {"stationxml"}, "nonlinloc": {"nll"}}


def layout_problems(paths) -> list[str]:
    """The rule each of ``paths`` (relative to ``tests/``, POSIX) breaks."""
    paths = [PurePosixPath(p) for p in paths]
    problems = []
    names = Counter(p.name for p in paths if p.name != "conftest.py")
    directories = {p.parts[0] for p in paths if len(p.parts) > 1} - {ORACLE}
    for name, count in sorted(names.items()):
        if count > 1:
            problems.append(f"{count} modules named {name}")
    for path in paths:
        if path.name == "conftest.py":
            continue
        if len(path.parts) == 1:
            continue  # tests/shared.py, ...
        directory = path.parts[0]
        if len(path.parts) > 2:
            problems.append(f"{path}: test modules are one directory deep")
        elif directory in SHARED_DIRECTORIES:
            continue
        elif directory == ORACLE:
            if path.stem.removeprefix("test_") not in directories - SHARED_DIRECTORIES:
                problems.append(f"{path}: name it test_<program directory>.py")
        elif path.name.startswith("test_"):
            if not path.name.startswith(f"test_{directory}_"):
                problems.append(f"{path}: name it test_{directory}_*.py")
        else:
            prefixes = {directory} | HELPER_PREFIXES.get(directory, set())
            if path.name not in {f"{p}_helpers.py" for p in prefixes}:
                problems.append(
                    f"{path}: name a helper module "
                    f"{' or '.join(sorted(f'{p}_helpers.py' for p in prefixes))}"
                )
    return problems


def python_files() -> list[str]:
    """Every Python module under ``tests/``, relative to it."""
    return sorted(
        p.relative_to(TESTS).as_posix()
        for p in TESTS.rglob("*.py")
        if not any(
            part == "__pycache__" or part.startswith(".")
            for part in p.relative_to(TESTS).parts
        )
    )


def test_test_files_follow_the_naming_rules():
    files = python_files()
    assert "core/test_test_layout.py" in files and "hash/hash_helpers.py" in files
    assert "oracle_tests/test_hash.py" in files
    assert layout_problems(files) == []


@pytest.mark.parametrize(
    ("paths", "problem"),
    [
        (["hash/test_io.py"], "name it test_hash_*.py"),
        (["hash/test_hashing.py"], "name it test_hash_*.py"),
        (["hash/helpers.py"], "name a helper module hash_helpers.py"),
        (["hash/hypodd_helpers.py"], "name a helper module hash_helpers.py"),
        (["inventory/x_helpers.py"], "inventory_helpers.py or stationxml_helpers"),
        (["hash/test_hash_a.py", "hypodd/test_hash_a.py"], "2 modules named"),
        (["core/_timing.py", "hash/_timing.py"], "2 modules named _timing.py"),
        (["hash/sub/test_hash_a.py"], "one directory deep"),
        (["hash/test_hash_a.py", "oracle_tests/test_hash_a.py"], "test_<program"),
        (["oracle_tests/test_hash.py"], "test_<program directory>.py"),
        (["core/conftest.py", "oracle_tests/test_core.py"], "test_<program"),
        (["hash/hash_helpers.py", "oracle_tests/hash_helpers.py"], "2 modules"),
    ],
)
def test_rules_catch_bad_names(paths, problem):
    problems = layout_problems(paths)
    assert problems and any(problem in p for p in problems), problems


@pytest.mark.parametrize(
    "paths",
    [
        ["conftest.py", "core/conftest.py", "hash/conftest.py"],
        ["shared.py", "core/_rich.py", "core/test_tables.py"],
        ["hash/test_hash_api.py", "hash/hash_helpers.py"],
        ["inventory/stationxml_helpers.py", "nonlinloc/nll_helpers.py"],
        ["hash/test_hash_api.py", "oracle_tests/test_hash.py"],
    ],
)
def test_rules_accept_good_names(paths):
    assert layout_problems(paths) == []
