"""``seis benchmark`` against the real originals: each comparison's
original measured once at a small size, and a run through the command
line that finds them all."""

from __future__ import annotations

import csv
import importlib

import pytest
from shared import SEISDVV, requires_reference

from seis import _cli
from seis.benchmark import _harness

#: Each program with an original that is not always installed, a small
#: size, and the oracles it needs.
ORIGINALS = {
    "hash": (3, ("hash_seis",)),
    "hypoinverse": (3, ("hyp2000",)),
    "nonlinloc": (3, ("Vel2Grid", "Grid2Time", "NLLoc")),
    "growclust": (8, ("growclust",)),
    "hypodd": (8, ("ph2dt", "hypoDD")),
    "isola": (5, ("isola_nocova",)),
    "octo": (5, ("pyocto",)),
    "real": (3, ("REAL",)),
    "source": (2, ("sourcespec",)),
    "surface": (3, ("srfdis96", "srfdrr96")),
    "dvv": (2, (SEISDVV,)),
}


def cases():
    for name, (size, oracles) in ORIGINALS.items():
        mod = importlib.import_module(f"seis.benchmark._programs.{name}")
        for case in mod.CASES:
            yield pytest.param(
                mod, case, size, id=f"{name}-{case}", marks=requires_reference(*oracles)
            )
    mod = importlib.import_module("seis.benchmark._programs.pick")
    yield pytest.param(
        mod,
        "filterpicker",
        1,
        id="pick-filterpicker",
        marks=requires_reference("filterpicker"),
    )


@pytest.mark.parametrize(("mod", "case", "size"), list(cases()))
def test_the_original_is_measured(monkeypatch, tmp_path, mod, case, size):
    monkeypatch.setenv("SEIS_BENCH_CACHE", str(tmp_path))
    if hasattr(mod, "NPTS"):
        monkeypatch.setattr(mod, "NPTS", 60_000)
    if hasattr(mod, "missing"):
        assert mod.missing() is None
    got = _harness.measure(mod, case, size, "original", 1, 2, 600.0, 1)
    assert {r["repeat"] for r in got} == {0, 1}
    assert all(r["seconds"] > 0 for r in got)
    if hasattr(mod.reference, "run_program"):  # a compiled program: its own run
        assert {r["scope"] for r in got} == {"call", "native"}


@requires_reference("hash_seis", "pyocto")
def test_a_run_finds_the_originals(tmp_path, capsys):
    out = tmp_path / "out"
    argv = ["benchmark", "--program", "hash", "octo", "--sizes", "5", "--threads", "1"]
    assert _cli.main([*argv, "--reps", "1", "--out", str(out)]) == 0
    for program in ("hash", "octo"):
        with (out / f"{program}.csv").open() as f:
            got = list(csv.DictReader(f))
        assert {r["status"] for r in got} == {"ok"}
        assert {r["implementation"] for r in got} == {"seis", "original"}
    assert "original not available" not in capsys.readouterr().out
