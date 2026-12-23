"""``seis benchmark``: runs through the command line and the installed
console script, missing originals, argument errors, the worker processes,
the summary and the record of the code measured."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import socket
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace

import pytest

import seis
from seis import _cli
from seis.benchmark import PROGRAMS, _run, _versions
from seis.benchmark._programs import pick as pick_bench

#: The cheap programs, and one run of them (`run`).
CHEAP = ["polarity", "xcorr"]
QUICK = ["--quick", "--reps", "1", "--threads", "1"]


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def no_originals(monkeypatch, tmp_path):
    """No reference program and no PyPI or Julia original."""
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("SEIS_BIN_DIR", str(empty))
    monkeypatch.setattr(pick_bench.reference, "have_filterpicker110", lambda: False)


def test_a_quick_seis_only_run(tmp_path, capsys):
    out = tmp_path / "out"
    argv = ["benchmark", *QUICK, "--seis-only", "--program", *CHEAP, "--out", str(out)]
    assert _cli.main(argv) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "machine.json",
        "polarity.csv",
        "xcorr.csv",
    ]
    for program in CHEAP:
        got = rows(out / f"{program}.csv")
        assert list(got[0]) == _run.COLUMNS
        assert {r["implementation"] for r in got} == {"seis"}
        assert {r["status"] for r in got} == {"ok"}
        assert {r["threads"] for r in got} == {"1"}
        assert all(float(r["seconds"]) > 0 for r in got)
    meta = json.loads((out / "machine.json").read_text())
    assert set(meta["programs"]) == set(CHEAP)
    run = meta["programs"]["xcorr"]
    assert run["quick"] is True and run["version"] == seis.__version__
    assert run["software"]["seis"] == seis.__version__
    assert set(run["machine"]) == {
        "cpu",
        "physical_cores",
        "logical_cpus",
        "memory_gb",
        "os",
    }
    # Nothing identifies the machine or its user.
    text = (out / "machine.json").read_text()
    for private in (socket.gethostname(), str(Path.home())):
        assert private not in text
    printed = capsys.readouterr().out
    assert f"writing to {out}" in printed
    table = printed[printed.index("program  ") :]
    assert "xcorr" in table and "polarity" in table and "original not" not in table


def test_the_installed_console_script(tmp_path):
    name = "seis.exe" if os.name == "nt" else "seis"
    script = Path(sysconfig.get_path("scripts")) / name
    out = tmp_path / "out"
    command = [str(script), "benchmark", *QUICK, "--program", "polarity"]
    done = subprocess.run(
        [*command, "--out", str(out)], capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert {r["status"] for r in rows(out / "polarity.csv")} == {"ok"}
    assert "polarity  " in done.stdout


def test_missing_originals_are_reported_and_seis_runs(
    tmp_path, capsys, no_originals, monkeypatch
):
    cases = {"filterpicker": pick_bench.CASES["filterpicker"]}
    monkeypatch.setattr(pick_bench, "CASES", cases)
    out = tmp_path / "out"
    seis.benchmark.run(
        ["hash", "pick", "xcorr"], sizes=[3], threads=[1], reps=1, out=out
    )
    got = rows(out / "hash.csv")
    original = [r for r in got if r["implementation"] == "original"]
    assert [r["status"] for r in original] == [
        "original not available: hash_seis not found (set SEIS_BIN_DIR)"
    ]
    assert original[0]["seconds"] == ""
    assert {r["status"] for r in got if r["implementation"] == "seis"} == {"ok"}
    picks = rows(out / "pick.csv")
    assert {r["status"] for r in picks if r["implementation"] == "original"} == {
        "original not available: filterpicker is not installed "
        "(pip install filterpicker==1.1.0)"
    }
    # ObsPy, the original of xcorr, is always there.
    assert {r["status"] for r in rows(out / "xcorr.csv")} == {"ok"}
    printed = capsys.readouterr().out
    table = printed[printed.index("program  ") :]
    assert "hash: original not available: hash_seis not found" in table
    assert "pick: original not available: filterpicker is not installed" in table
    xcorr = next(line for line in table.splitlines() if line.startswith("xcorr"))
    assert xcorr.endswith("x")  # a speed-up


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--program", "nope"], "invalid choice: 'nope'"),
        (["--sizes", "a,b"], "not a list of integers: 'a,b'"),
        (["--sizes", "0,3"], "sizes: positive integers needed, not [0, 3]"),
        (["--sizes", ","], "sizes: positive integers needed, not []"),
        (["--threads", "-1"], "threads: positive integers needed, not [-1]"),
        (["--reps", "0"], "reps: positive integers needed, not [0]"),
        (["--reps", "two"], "invalid int value: 'two'"),
        (["--quick", "--sizes", "3"], "not allowed with argument --quick"),
    ],
)
def test_argument_errors(tmp_path, capsys, argv, message):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exit_:
        _cli.main(["benchmark", *argv, "--out", str(out)])
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: seis benchmark ")
    assert message in err
    assert not out.exists()


@pytest.mark.parametrize("programs", [["nope"], []])
def test_run_refuses_unknown_programs(programs):
    with pytest.raises(ValueError, match=r"programs: .* not among waveform, "):
        seis.benchmark.run(programs)


@pytest.mark.parametrize(
    "kwargs", [{"sizes": [1.5]}, {"threads": [True]}, {"reps": 2.0}]
)
def test_run_refuses_what_is_not_an_integer(kwargs, tmp_path):
    with pytest.raises(ValueError, match="positive integers needed"):
        seis.benchmark.run(["polarity"], out=tmp_path / "out", **kwargs)
    assert not (tmp_path / "out").exists()


def test_a_program_named_twice_runs_once(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(
        _run, "run_program", lambda name, *args: ran.append(name) or ([], {})
    )
    argv = ["benchmark", "--program", "polarity", "--program", "polarity", "xcorr"]
    assert _cli.main([*argv, "--seis-only", "--out", str(tmp_path)]) == 0
    assert ran == ["polarity", "xcorr"]


@pytest.mark.parametrize("name", ["obspy", "another"])
def test_programs_that_need_obspy_are_left_out_without_it(
    name, tmp_path, monkeypatch, capsys
):
    def module(program):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(_run, "module", module)
    if name != "obspy":
        with pytest.raises(ModuleNotFoundError, match="another"):
            _run.run(["xcorr"], quick=True, out=tmp_path)
        return
    _run.run(["xcorr"], quick=True, out=tmp_path)
    assert "xcorr: not run, as ObsPy is not installed" in capsys.readouterr().out


def test_the_default_output_is_a_new_dated_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = seis.benchmark.run(["polarity"], sizes=[10], threads=[1], reps=1)
    second = seis.benchmark.run(["polarity"], sizes=[10], threads=[1], reps=1)
    name = f"seis-benchmark-{dt.date.today().isoformat()}"
    assert (first, second) == (Path(name), Path(f"{name}-2"))
    assert (tmp_path / second / "polarity.csv").is_file()


def test_a_rerun_keeps_the_other_programs_entries(tmp_path):
    out = tmp_path / "out"
    seis.benchmark.run(["polarity"], sizes=[10], threads=[1], reps=1, out=out)
    meta = json.loads((out / "machine.json").read_text())
    meta["machine"] = "an old top-level record"
    (out / "machine.json").write_text(json.dumps(meta))
    seis.benchmark.run(["xcorr"], sizes=[10], threads=[1], reps=1, out=out)
    meta = json.loads((out / "machine.json").read_text())
    assert set(meta) == {"programs"}
    assert set(meta["programs"]) == {"polarity", "xcorr"}


def test_the_worker_measures_in_process(capsys, monkeypatch):
    argv = ["polarity", "polarity", "20", "seis", "1", "2", "20", "1"]
    _run.worker(argv)
    first = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(sys, "argv", ["-c", *argv])
    _run.worker()
    second = json.loads(capsys.readouterr().out)
    for got in (first, second):
        assert [(r["repeat"], r["scope"]) for r in got] == [(0, "call"), (1, "call")]


def test_a_failed_worker_becomes_a_row(tmp_path, capsys):
    got = _run.run_one("waveform", "nope", 1, "seis", 1, 1, 20.0, 1, tmp_path)
    assert len(got) == 1
    assert got[0]["status"].startswith("failed (exit 1): KeyError: 'nope'")
    assert "KeyError" in capsys.readouterr().err


def test_a_worker_without_timings_becomes_a_row(tmp_path, monkeypatch):
    monkeypatch.setattr(_run, "WORKER", "print('no json')")
    got = _run.run_one("polarity", "polarity", 10, "seis", 1, 1, 20.0, 1, tmp_path)
    assert got == [{"status": "failed: no timings from the worker"}]


def test_a_worker_over_time_becomes_a_row(tmp_path, monkeypatch):
    monkeypatch.setattr(_run, "TIMEOUT", 0.001)
    got = _run.run_one("polarity", "polarity", 10, "seis", 1, 1, 20.0, 1, tmp_path)
    assert got == [{"status": "failed: over 0.001 s"}]


def test_the_plan(monkeypatch):
    from seis.benchmark._programs import octo, polarity, xcorr

    def plan(mod, ncpu=4, **kw):
        options = dict(quick=False, sizes=None, threads=None, seis_only=False)
        options.update(kw)
        return [
            (size, impl, threads)
            for _, _, size, impl, threads in _run.plan(
                mod, SimpleNamespace(**options), ncpu
            )
        ]

    curve = [(10000, "seis", t) for t in (1, 2, 4)]
    assert plan(xcorr)[:4] == [
        (100, "seis", 1),
        (100, "seis", 4),
        (100, "original", 1),
        (1000, "seis", 1),
    ]
    assert [p for p in plan(xcorr) if p[0] == 10000] == [
        *curve,
        (10000, "original", 1),
    ]
    assert plan(xcorr, quick=True) == [
        (100, "seis", 1),
        (100, "seis", 4),
        (100, "original", 1),
        (1000, "seis", 1),
        (1000, "seis", 2),
        (1000, "seis", 4),
        (1000, "original", 1),
    ]
    assert plan(xcorr, sizes=[7], threads=[3], seis_only=True) == [(7, "seis", 3)]
    # PyOcto is threaded: it runs on seis's thread counts.
    assert plan(octo, sizes=[5], threads=[1, 3]) == [
        (5, "seis", 1),
        (5, "seis", 3),
        (5, "original", 1),
        (5, "original", 3),
        (5, "seis", 1),
        (5, "seis", 3),
        (5, "original", 1),
        (5, "original", 3),
    ]
    monkeypatch.setattr(polarity, "PARALLEL", False, raising=False)
    assert plan(polarity, sizes=[5], threads=[2]) == [(5, "seis", 1)]


def test_the_summary_table_and_notes():
    def row(impl, threads, seconds, scope="call", status="ok", case="c"):
        return dict(
            program="hash",
            case=case,
            size=1000,
            unit="events",
            implementation=impl,
            threads=threads,
            scope=scope,
            seconds=seconds,
            status=status,
        )

    table = _run.summary_table(
        [
            row("seis", 1, 4.0),
            row("seis", 2, 3.0),
            row("seis", 2, 1.0),
            row("original", 1, 9.0),
            row("original", 1, 2.0, scope="native"),
            row("original", 1, 6.0, scope="native"),
            # a case whose seis run failed: no line
            row("seis", 1, None, status="failed (exit 1): boom", case="d"),
            row("original", 1, 0.002, case="d"),
            # one without an original
            row("seis", 1, 0.0005, case="e"),
            row("original", 1, None, status="original not available: x", case="e"),
            row("original", 1, None, status="original not available: x", case="e"),
        ]
    ).splitlines()
    assert table[0].split() == [
        "program",
        "case",
        "size",
        "threads",
        "seis",
        "original",
        "speed-up",
    ]
    # seis's median on its most threads, the original's own run (native)
    assert " ".join(table[1].split()) == "hash c 1,000 events 2 2 s 4 s 2x"
    assert " ".join(table[2].split()) == "hash e 1,000 events 1 0.5 ms - -"
    assert table[3:] == [
        "",
        "hash d (seis): failed (exit 1): boom",
        "hash: original not available: x",
    ]


def test_load_average_where_there_is_none(monkeypatch):
    monkeypatch.delattr(os, "getloadavg", raising=False)
    assert _run.load() is None
    assert _run._load_text(None) == ""


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_the_code_measured(tmp_path, monkeypatch):
    monkeypatch.setattr(_versions, "checkout", lambda: None)
    assert _run.code_version(tmp_path) == {
        "commit": None,
        "dirty": None,
        "package": "seis",
        "version": seis.__version__,
    }
    root = tmp_path / "checkout"
    root.mkdir()
    git(root, "init", "-q")
    (root / "code.py").write_text("x = 1\n")
    git(root, "add", "code.py")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    monkeypatch.setattr(_versions, "checkout", lambda: root)
    found = _run.code_version(root / "results")
    assert len(found["commit"]) == 40 and found["dirty"] is False
    # The run's own output does not count as a change of the code...
    (root / "results").mkdir()
    (root / "results" / "x.csv").write_text("1\n")
    (root / "results" / "machine.json").write_text("{}\n")
    assert _run.code_version(root / "results")["dirty"] is False
    assert _run.code_version(root)["dirty"] is True  # not its output
    assert _run.code_version(tmp_path / "elsewhere")["dirty"] is True
    (root / "results" / "x.csv").unlink()
    (root / "results" / "machine.json").unlink()
    (root / "x.csv").write_text("1\n")
    assert _run.code_version(root)["dirty"] is False
    (root / "x.csv").unlink()
    # ...but other files there do, even with the output in the checkout.
    (root / "code.py").write_text("x = 2\n")
    assert _run.code_version(tmp_path / "elsewhere")["dirty"] is True
    assert _run.code_version(root)["dirty"] is True
    # Where git fails, nothing is recorded (its errors name paths).
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "no-repository"))
    found = _run.code_version(root)
    assert (found["commit"], found["dirty"]) == (None, None)


def test_a_command_that_cannot_run_prints_nothing(tmp_path):
    assert _run._stdout([str(tmp_path / "no-such-program")]) is None
    assert _run._stdout([sys.executable, "-c", "raise SystemExit(1)"]) is None
    assert _run._stdout([sys.executable, "-c", "print(1)"]) == "1\n"


def test_every_program_is_listed():
    folder = Path(_run.__file__).parent / "_programs"
    modules = {p.stem for p in folder.glob("*.py") if not p.stem.startswith("_")}
    assert modules == set(PROGRAMS)
