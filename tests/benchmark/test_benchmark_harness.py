"""The timing rules of the benchmarks, and the record of the machine and
software they ran on."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import seis
from seis.benchmark import _harness, _versions
from seis.benchmark._harness import Case
from seis.test.reference import _programs


def fake_program(bin_dir: Path, name: str) -> Path:
    """An empty executable named as the reference program ``name``."""
    path = bin_dir / _programs._executable_name(name)
    path.write_text("")
    path.chmod(0o755)
    return path


def module(run, **extra):
    return SimpleNamespace(
        CASES={"c": Case("items", (1,), quick=(1,), realistic=1)},
        setup=lambda case, size: [size],
        run_seis=run,
        **extra,
    )


def test_a_warm_up_then_the_repetitions():
    calls = []
    got = _harness.measure(
        module(lambda case, inputs, threads: calls.append(inputs)),
        "c",
        3,
        "seis",
        1,
        4,
        60.0,
        1,
    )
    assert len(calls) == 5  # the warm-up is not recorded
    assert [r["repeat"] for r in got] == [0, 1, 2, 3]


def test_slow_measurements_get_fewer_repetitions():
    def slow(case, inputs, threads):
        time.sleep(0.02)

    got = _harness.measure(module(slow), "c", 1, "seis", 1, 10, 0.05, 2)
    assert [r["repeat"] for r in got] == [0, 1]  # the minimum, over the budget


def test_extra_scopes_and_a_fresh_copy_before_each_run():
    seen = []

    def run(case, inputs, threads):
        seen.append(inputs)
        return {"engine": 0.5, "call": None}

    mod = module(run, prepare=lambda case, inputs, impl: [*inputs, impl])
    got = _harness.measure(mod, "c", 2, "seis", 1, 2, 60.0, 1)
    assert [(r["scope"], r["seconds"]) for r in got] == [("engine", 0.5)] * 2
    assert seen == [[2, "seis"]] * 3 and seen[0] is not seen[1]


def test_timed_sums_the_wrapped_calls_and_restores_them():
    target = SimpleNamespace(work=lambda x: time.sleep(x) or x, boom=lambda: 1 / 0)
    saved = (target.work, target.boom)
    with _harness.timed((target, "work"), (target, "boom")) as spent:
        assert target.work(0.01) == 0.01
        target.work(0.01)
        with pytest.raises(ZeroDivisionError):
            target.boom()
    assert spent[0] >= 0.02
    assert (target.work, target.boom) == saved
    with pytest.raises(KeyError), _harness.timed((target, "work")):
        raise KeyError
    assert target.work is saved[0]


def test_cpu_count_without_affinity(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert _harness.cpu_count() == (os.cpu_count() or 1)


# ------------------------------------------------------------------ versions


def test_nothing_identifies_the_machine():
    hw = _versions.hardware(3)
    assert hw["logical_cpus"] == 3
    text = repr(hw)
    for private in (os.environ.get("USER") or "\0", str(Path.home())):
        assert private not in text


def test_cpu_details_from_linux(monkeypatch, tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text(
        "processor : 0\nmodel name : Some CPU @ 2GHz\nphysical id : 0\ncore id : 0\n\n"
        "processor : 1\nmodel name : Some CPU @ 2GHz\nphysical id : 0\ncore id : 0\n\n"
        "processor : 2\nmodel name : Some CPU @ 2GHz\nphysical id : 0\ncore id : 1\n"
    )
    monkeypatch.setattr(_versions, "CPUINFO", info)
    assert (_versions._cpu_model(), _versions._physical_cores()) == (
        "Some CPU @ 2GHz",
        2,
    )
    info.write_text("processor : 0\n")
    assert _versions._physical_cores() is None
    monkeypatch.setattr(_versions, "CPUINFO", tmp_path / "none")
    assert _versions._physical_cores() is None
    monkeypatch.setattr(_versions.platform, "processor", lambda: "")
    monkeypatch.setattr(_versions.platform, "machine", lambda: "arm64")
    assert _versions._cpu_model() == "arm64"


def test_memory_where_it_is_unknown(monkeypatch):
    monkeypatch.delattr(os, "sysconf", raising=False)
    assert _versions._memory_gb() is None


def test_a_command_that_cannot_run_prints_nothing(tmp_path):
    assert _versions._output([str(tmp_path / "no-such-program")]) == ""
    assert "hi" in _versions._output([sys.executable, "-c", "print('hi')"])


@pytest.fixture
def sources(tmp_path, monkeypatch):
    """A source tree with vendored versions, a reference build of it with
    its CMake records, and programs that print their banners."""
    root = tmp_path / "src"
    (root / "vendor" / "nonlinloc" / "src" / "include").mkdir(parents=True)
    (root / "vendor" / "README.md").write_text(
        "| Directory | Program | Upstream | Version | License |\n"
        "|---|---|---|---|---|\n"
        "| `hash/` | HASH | x | v1.2 | PD |\n"
        f"| `growclust/` | GrowClust | x | commit {'a' * 40} | GPL |\n"
        f"| `nonlinloc/` | NonLinLoc | x | commit {'b' * 40} | GPL |\n"
        f"| (not vendored) | HypoDD | x | commit {'c' * 40} | none |\n"
        f"| `real/` | REAL (Rapid Earthquake ...) | x | commit {'d' * 40} | MIT |\n"
        "| `cps/` | srfdis96 (Computer Programs in Seismology) | x | 3.30 | MIT |\n"
    )
    (root / "vendor" / "nonlinloc" / "src" / "include" / "GridLib.h").write_text(
        '#define PVER "7.1.07"\n'
    )
    build = tmp_path / "build" / "reference"
    bin_dir = build / "seis" / "bin"
    bin_dir.mkdir(parents=True)
    for name in (
        "hyp2000",
        "hash_seis",
        "isola_nocova",
        "growclust",
        "NLLoc",
        "hypoDD",
        "ph2dt",
        "REAL",
        "srfdis96",
        "xspecfem2D",
    ):
        fake_program(bin_dir, name)
    files = build / "cmake" / "CMakeFiles" / "4.0"
    files.mkdir(parents=True)
    (build / "cmake" / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={root}\n"
    )
    (files / "CMakeCCompiler.cmake").write_text(
        'set(CMAKE_C_COMPILER_ID "GNU")\nset(CMAKE_C_COMPILER_VERSION "15.3.0")\n'
    )
    monkeypatch.setenv("SEIS_BIN_DIR", str(bin_dir))
    monkeypatch.delenv("SEIS_JULIA", raising=False)
    banners = {
        "hyp2000": "HYPOINVERSE 2000 VERSION 1.41 ...",
        "hypoDD": "starting hypoDD (v2.1beta - 06/15/2016)",
        "ph2dt": "starting ph2dt (v2.1b - 08/2012)",
        "rustc": "rustc 1.90.0 (abc)",
        "julia": "julia version 1.10.10",
        "gfortran": "GNU Fortran (conda) 15.3.0\n",
        "gcc": "gcc 15.3.0\n",
    }
    monkeypatch.setattr(
        _versions, "_output", lambda command, stdin="": banners[Path(command[0]).stem]
    )
    return root


def test_the_software_of_a_full_setup(sources, monkeypatch):
    from seis.test.reference.dvv import core as dvv

    monkeypatch.setattr(dvv, "project", lambda: Path("julia-project"))
    monkeypatch.setattr(_versions._python, "version", lambda _, name: f"{name} 1")
    sw = _versions.software()
    assert sw["seis"] == seis.__version__
    assert {k: v for k, v in sw.items() if k not in _versions.PACKAGES} == {
        "Python": sw["Python"],
        "Rust": "1.90.0",
        "Hypoinverse": "1.41",
        "HASH": "v1.2",
        "ISOLA": _versions.ISOLA_RELEASE,
        "REAL": "commit dddddddddd",
        "Computer Programs in Seismology": "3.30",
        "SPECFEM2D": _versions.SPECFEM2D_RELEASE,
        "GrowClust": "commit aaaaaaaaaa",
        "NonLinLoc": "7.1.07 (commit bbbbbbbbbb)",
        "hypoDD": "2.1beta - 06/15/2016 (commit cccccccccc)",
        "ph2dt": "2.1b - 08/2012",
        "SeisDvv.jl": f"commit {dvv.SEISDVV_COMMIT[:10]}",
        "Julia": "1.10.10",
        "pySATSI": "pySATSI 1",
        "etas": "etas 1",
        # from the build's records, else the compiler on the PATH
        "C compiler": "GNU 15.3.0",
        "Fortran compiler": "GNU 15.3.0",
    }


def test_the_software_of_a_run_without_the_originals(sources, monkeypatch):
    def probe(command, stdin=""):
        raise AssertionError(f"{command} probed")

    monkeypatch.setattr(_versions, "_output", lambda command, stdin="": "rustc 1.90.0")
    sw = _versions.software(originals=False)
    assert sw["Rust"] == "1.90.0"
    assert all(sw[k] is None for k in _versions.ORIGINALS)
    monkeypatch.setattr(_versions, "_output", probe)
    with pytest.raises(AssertionError, match="probed"):
        _versions.software()


def test_programs_found_through_a_relative_path(sources, monkeypatch):
    """A relative SEIS_BIN_DIR still finds the programs from another
    working directory (they run in temporary ones)."""
    bin_dir = Path(os.environ["SEIS_BIN_DIR"])
    monkeypatch.chdir(bin_dir.parent)
    monkeypatch.setenv("SEIS_BIN_DIR", bin_dir.name)
    path = Path(_versions._bin("growclust"))
    assert path.is_absolute()
    assert path == bin_dir / _programs._executable_name("growclust")


def test_the_software_without_the_originals(monkeypatch, tmp_path):
    monkeypatch.delenv("SEIS_BIN_DIR", raising=False)
    monkeypatch.setattr(_versions, "checkout", lambda: None)
    monkeypatch.setattr(_versions, "_output", lambda command, stdin="": "")
    monkeypatch.setitem(sys.modules, "seis.test.reference.dvv", None)
    monkeypatch.setattr(_versions, "_package", lambda name: None)
    monkeypatch.setattr(_versions._python, "version", lambda *_: None)
    sw = _versions.software()
    assert sw["Python"]
    assert all(v is None for k, v in sw.items() if k != "Python"), sw


def test_versions_without_a_vendored_nonlinloc_or_its_commit(sources):
    (sources / "vendor" / "nonlinloc" / "src" / "include" / "GridLib.h").unlink()
    assert _versions.software()["NonLinLoc"] is None
    (sources / "vendor" / "nonlinloc" / "src" / "include" / "GridLib.h").write_text(
        '#define PVER "7.1.07"\n'
    )
    readme = sources / "vendor" / "README.md"
    readme.write_text(readme.read_text().replace(f"commit {'b' * 40}", "7.1"))
    assert _versions.software()["NonLinLoc"] == "7.1.07 (7.1)"
    text = "\n".join(
        line for line in readme.read_text().splitlines() if "NonLinLoc" not in line
    )
    readme.write_text(text)
    assert _versions.software()["NonLinLoc"] == "7.1.07"
    readme.unlink()
    assert _versions._vendored() == {}


def test_seisdvv_not_set_up(monkeypatch):
    from seis.test.reference.dvv import core as dvv

    monkeypatch.setattr(dvv, "project", lambda: None)
    assert _versions._seisdvv() is None


def test_where_the_sources_are(monkeypatch, tmp_path):
    here = Path("checkout")
    monkeypatch.setattr(_versions, "checkout", lambda: here)
    monkeypatch.delenv("SEIS_BIN_DIR", raising=False)
    assert _versions.sources() == here
    bin_dir = tmp_path / "build" / "reference" / "seis" / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setenv("SEIS_BIN_DIR", str(bin_dir))
    assert _versions.sources() == here  # no reference programs
    fake_program(bin_dir, "growclust")
    assert _versions.sources() == here  # no CMake cache
    cache = tmp_path / "build" / "reference" / "cmake" / "CMakeCache.txt"
    cache.parent.mkdir()
    cache.write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path / 'gone'}\n")
    assert _versions.sources() == here  # its sources are gone
    (tmp_path / "gone" / "vendor").mkdir(parents=True)
    assert _versions.sources() == tmp_path / "gone"


def test_the_checkout_seis_runs_from(monkeypatch, tmp_path):
    root = _versions.checkout()
    if root is not None:  # an editable install
        assert (root / "src" / "seis" / "benchmark" / "_versions.py").is_file()
    monkeypatch.setattr(_versions, "__file__", str(tmp_path / "a" / "b" / "c" / "d.py"))
    assert _versions.checkout() is None
    (tmp_path / ".git").mkdir()
    (tmp_path / "src" / "seis").mkdir(parents=True)
    assert _versions.checkout() == tmp_path


def test_an_absent_package_has_no_version():
    assert _versions._package("no-such-package-of-seis") is None
