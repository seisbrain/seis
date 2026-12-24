"""
Every list of seis's programs agrees with the one in ``docs/programs.toml``:
what ``scripts/programs.py --check``, which the lint job runs too, finds.
"""

import json
import runpy
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "programs.py"

pytestmark = pytest.mark.skipif(
    not (SCRIPT.is_file() and (ROOT / "src").is_dir()),
    reason="the sources are not here (the tests run outside the repository)",
)


def test_every_list_agrees():
    check = [sys.executable, str(SCRIPT), "--check"]
    out = subprocess.run(check, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_what_a_new_program_lacks_is_named():
    script = runpy.run_path(str(SCRIPT))
    programs = script["load"]()
    new = {key: ["foo"] for key in ("functions", "papers", "selftest", "oracle_tests")}
    new |= {"package": "seis.source.foo", "crates": ["seis-foo"], "about": "foo"}
    programs["foo"] = programs["hash"] | new | {"benchmarks": ["foo"]}
    lacking = {
        "crates/": "seis-foo",
        "Cargo.toml": "seis-foo",
        "crates/seis-py/Cargo.toml": "seis-foo",
        "crates/seis-py/src/lib.rs (mod)": "foo",
        "crates/seis-py/src/lib.rs (add_submodule)": "foo",
        "fuzz/": "foo",
        "modules= of the __init__.py of a task": "seis.source.foo",
        "the docstring of seis": "seis.source.foo",
        "the docstring of seis.source": "seis.source.foo",
        "src/seis/citations/references.bib": "foo",
        "src/seis/test/_selftest.py (CHECKS)": "foo",
        "src/seis/benchmark/_programs/__init__.py": "foo",
        "tests/oracle_tests/": "foo",
        "docs/user_guide/": "foo",
        "docs/about/": "foo",
        "docs/index.qmd (cards)": "foo",
        "docs/user_guide/workflow.qmd (Which program?)": "foo",
        "docs/great-docs.yml (reference)": "seis.source.foo.foo",
    }
    assert list(script["missing"](programs)) == [
        f"{where} lacks {name}" for where, name in lacking.items()
    ]
    assert script["written"](programs)["docs/great-docs.yml"].count("- foo.qmd") == 2


def test_a_program_the_list_lacks_is_named():
    script = runpy.run_path(str(SCRIPT))
    programs = script["load"]()
    del programs["satsi"]
    missing = set(script["missing"](programs))
    assert "docs/programs.toml lacks satsi, which fuzz/ has" in missing
    assert "docs/programs.toml lacks satsi, which docs/index.qmd (cards) has" in missing


def test_every_comparison_has_a_page_and_its_timings():
    from seis.benchmark import PROGRAMS

    folder = ROOT / "docs" / "benchmarks"
    pages = [p.stem.split("-", 1)[1] for p in sorted(folder.glob("[0-9]*.qmd"))]
    assert pages == list(PROGRAMS)  # in the same order
    assert {p.stem for p in (folder / "data").glob("*.csv")} == set(PROGRAMS)
    measured = json.loads((folder / "data" / "machine.json").read_text())
    assert set(measured["programs"]) == set(PROGRAMS)
    for name in PROGRAMS:
        timings = pd.read_csv(folder / "data" / f"{name}.csv")
        timings = timings[timings["status"] == "ok"]
        program = import_module(f"seis.benchmark._programs.{name}")
        both = {"seis", "original"} if program.ORIGINAL else {"seis"}
        for case in program.CASES:
            rows = timings[timings["case"] == case]
            assert set(rows["implementation"]) == both, (name, case)
