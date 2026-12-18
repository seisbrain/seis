"""
The ``--oracle`` switch of ``tests/conftest.py``: the tests in
``tests/oracle_tests`` skip without it, and with it a missing oracle fails
the run, naming what is missing and how to get it.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import shared

from seis.test.reference import _programs as programs

TESTS = Path(__file__).resolve().parents[1]

ORACLE_TEST = """
from shared import requires_reference

pytestmark = requires_reference("hyp2000")


def test_compares():
    pass
"""

OWN_SKIP = """
import pytest


@pytest.mark.skipif(True, reason="its own reason")
def test_skipped():
    pass
"""


def run_suite(tmp_path, *args, bin_dir, files=None):
    """pytest in a fresh interpreter on a copy of ``tests/conftest.py`` and
    ``tests/shared.py`` with ``files`` (path: text), ``SEIS_BIN_DIR`` set
    to ``bin_dir``."""
    root = tmp_path / "suite"
    for name in ("conftest.py", "shared.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(TESTS / name, root / name)
    files = files or {
        "oracle_tests/test_hash.py": ORACLE_TEST,
        "hash/test_hash_plain.py": "def test_plain():\n    pass\n",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    env = dict(os.environ, SEIS_BIN_DIR=str(bin_dir))
    env.pop("SEIS_HYPODD_EXAMPLES", None)
    env.pop("SEIS_ISOLA_EXAMPLE", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-rs", "-p", "no:cacheprovider", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_oracle_tests_skip_without_the_switch(tmp_path):
    files = {
        "oracle_tests/test_hash.py": ORACLE_TEST,
        "oracle_tests/test_pick.py": ORACLE_TEST + OWN_SKIP,
        "hash/test_hash_plain.py": "def test_plain():\n    pass\n",
    }
    proc = run_suite(tmp_path, bin_dir=tmp_path, files=files)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "1 passed, 3 skipped" in proc.stdout
    # The reason is the switch's, also where a test has its own.
    assert proc.stdout.count("oracle test (run pytest --oracle)") == 3
    assert "its own reason" not in proc.stdout


def test_a_missing_oracle_fails_the_run(tmp_path):
    proc = run_suite(tmp_path, "--oracle", bin_dir=tmp_path)
    assert proc.returncode == pytest.ExitCode.USAGE_ERROR, proc.stdout + proc.stderr
    assert "['hyp2000']" in proc.stderr
    assert "scripts/build_reference.sh" in proc.stderr
    # Deselected, the test needs no oracle.
    proc = run_suite(tmp_path, "--oracle", "-k", "plain", bin_dir=tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "1 passed, 1 deselected" in proc.stdout


def test_oracle_tests_run_with_the_switch(tmp_path):
    exe = tmp_path / programs._executable_name("hyp2000")
    exe.write_bytes(b"")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    proc = run_suite(tmp_path, "--oracle", bin_dir=tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "2 passed" in proc.stdout


def test_oracle_tests_outside_their_directory_fail(tmp_path):
    proc = run_suite(
        tmp_path, bin_dir=tmp_path, files={"hash/test_hash_x.py": ORACLE_TEST}
    )
    assert proc.returncode == pytest.ExitCode.USAGE_ERROR, proc.stdout + proc.stderr
    assert "move it to tests/oracle_tests" in proc.stderr


def test_missing_oracles(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIS_BIN_DIR", str(tmp_path))
    monkeypatch.delenv("SEIS_HYPODD_EXAMPLES", raising=False)
    monkeypatch.setattr(shared, "_package_version", lambda name: None)
    problems = shared.missing_oracles(
        ["hyp2000", "NLLoc", "pyocto", "filterpicker", "hypodd_examples"]
    )
    assert len(problems) == 4, problems
    assert "['NLLoc', 'hyp2000']" in problems[0]
    assert "pip install pyocto==0.2.2" in problems[1]
    assert "pip install filterpicker==1.1.0" in problems[2]
    assert "SEIS_HYPODD_EXAMPLES" in problems[3]
    # Installed at another version, a package is missing too.
    monkeypatch.setattr(shared, "_package_version", lambda name: "9.9")
    assert "found 9.9" in shared.missing_oracles(["filterpicker"])[0]
    # SourceSpec needs six, which it does not declare.
    monkeypatch.setattr(
        shared, "_package_version", lambda name: "1.8" if name == "sourcespec" else None
    )
    (problem,) = shared.missing_oracles(["sourcespec"])
    assert "without six" in problem and "pip install sourcespec==1.8 six" in problem
    # Next to any directory of SEIS_BIN_DIR, which may be shallow.
    examples = tmp_path / "cmake/_deps/hypodd_upstream-src/examples"
    (examples / "example1").mkdir(parents=True)
    bin_dirs = [os.path.abspath(os.sep), str(tmp_path / "seis/bin")]
    monkeypatch.setenv("SEIS_BIN_DIR", os.pathsep.join(bin_dirs))
    assert shared.hypodd_examples() == examples.resolve()
    monkeypatch.setenv("SEIS_HYPODD_EXAMPLES", str(examples))
    assert shared.hypodd_examples() == examples
    # ISOLA's Event20 example, the same way.
    monkeypatch.delenv("SEIS_ISOLA_EXAMPLE", raising=False)
    (problem,) = shared.missing_oracles(["isola_example"])
    assert "SEIS_ISOLA_EXAMPLE" in problem and "zenodo.16745285" in problem
    event20 = tmp_path / "cmake/_deps/isola_event20-src"
    (event20 / "invert").mkdir(parents=True)
    (event20 / "invert/inpinv.dat").write_text("")
    assert shared.isola_example() == event20.resolve()
    assert shared.missing_oracles(["isola_example"]) == []
    monkeypatch.setenv("SEIS_ISOLA_EXAMPLE", str(event20))
    assert shared.isola_example() == event20
    # SeisDvv.jl: a Julia project with a Manifest.toml.
    monkeypatch.setenv("SEIS_SEISDVV_PROJECT", str(tmp_path / "none"))
    (problem,) = shared.missing_oracles(["seisdvv"])
    assert "SEIS_SEISDVV_PROJECT" in problem and "setup.jl" in problem
    (tmp_path / "jl").mkdir()
    (tmp_path / "jl/Manifest.toml").write_text("")
    monkeypatch.setenv("SEIS_SEISDVV_PROJECT", str(tmp_path / "jl"))
    monkeypatch.setenv("SEIS_JULIA", sys.executable)
    assert shared.missing_oracles(["seisdvv"]) == []
    assert shared.missing_oracles(["hypodd_examples"]) == []
    with pytest.raises(AssertionError, match="unknown oracles"):
        shared.requires_reference("no_such_program")
