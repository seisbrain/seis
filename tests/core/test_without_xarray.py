"""
seis without xarray, which only the conversions to its arrays need: the module
that may import it, and an interpreter where it cannot be imported that runs
the self-test.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import seis
from seis import greens


def test_imports_of_xarray():
    root = Path(seis.__file__).parent
    found = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module]
            if any(name.partition(".")[0] == "xarray" for name in names):
                found.add(path.relative_to(root).as_posix())
    assert found == {"_patch/_convert.py"}


SELF_TEST = """
import sys

sys.modules["xarray"] = None
import seis.test

result = seis.test.test(verbose=False)
print(result[["check", "status", "error"]].to_string())
sys.exit(not (result["status"] == "ok").all())
"""


def test_the_self_test_runs():
    """Every program, with nothing skipped but what `test_selftest` allows."""
    run = subprocess.run(
        [sys.executable, "-c", SELF_TEST], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr


def test_the_conversions_say_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "xarray", None)
    store = greens.wholespace.compute(
        velocity_p=6000.0, velocity_s=3500.0, density=2700.0, source_depths=[5000.0],
        distances=[0.0, 80000.0], sampling_rate=2.0, duration=60.0,
    )  # fmt: skip
    for value in (seis.Patch(np.zeros(3), {"time": np.arange(3.0)}, "time"), store):
        with pytest.raises(ImportError, match="xarray: pip install xarray"):
            value.to_xarray()
