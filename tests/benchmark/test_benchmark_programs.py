"""Each comparison of ``seis benchmark`` measured in process at a small
size: seis always; the originals that are always installed (ObsPy, SciPy)
for real; the others with their reference wrapper replaced by a recorder
(``tests/oracle_tests/test_benchmark.py`` runs them for real)."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import seis.associate.octo.compat as octo_port
from seis.benchmark import PROGRAMS, _harness
from seis.test.reference import _programs as reference_programs


def program(name):
    return importlib.import_module(f"seis.benchmark._programs.{name}")


#: A small size of each program's cases, and smaller module constants.
SMALL = {
    "waveform": (2, {"NPTS": 5000}),
    "inventory": (2, {"NPTS": 6000}),
    "xcorr": (10, {}),
    "cluster": (5, {}),
    "dvv": (2, {}),
    "pick": (1, {"NPTS": 60_000}),
    "polarity": (10, {}),
    "octo": (5, {}),
    "real": (3, {}),
    "hypoinverse": (3, {}),
    "nonlinloc": (3, {}),
    "growclust": (8, {}),
    "hypodd": (8, {}),
    "hash": (3, {}),
    "isola": (2, {"N_STATIONS": 3, "SAMPLES": 256}),
    "source": (2, {}),
    "taup": (1, {"DEPTHS": 2}),
    "surface": (3, {"MODES": 2}),
    "specfem2d": (4, {"DURATION": 0.2}),
    "satsi": (4, {"SAMPLES": {"tensor": 5, "field": 5}, "MECHANISMS_PER_CELL": 12}),
    "etas": (1, {}),
}

#: The programs whose original is always installed.
ALWAYS = ("waveform", "inventory", "xcorr", "cluster", "taup")


@pytest.fixture
def cache(monkeypatch, tmp_path):
    """The run's cache of shared inputs, as `seis.benchmark.run` sets it."""
    monkeypatch.setenv("SEIS_BENCH_CACHE", str(tmp_path))
    return tmp_path


def small(monkeypatch, name):
    size, constants = SMALL[name]
    mod = program(name)
    for key, value in constants.items():
        monkeypatch.setattr(mod, key, value)
    return mod, size


def measure(mod, case, size, impl, threads=1, reps=1):
    return _harness.measure(mod, case, size, impl, threads, reps, 60.0, 1)


def check_rows(got, reps=1, scopes=("call",), untimed=()):
    """Every repetition has every scope, all timed but ``untimed`` (a stub
    original reports no time of its own)."""
    assert {r["repeat"] for r in got} == set(range(reps))
    assert {r["scope"] for r in got} == set(scopes)
    assert all(r["seconds"] > 0 for r in got if r["scope"] not in untimed)


def test_every_program_has_a_small_size():
    assert set(SMALL) == set(PROGRAMS)


@pytest.mark.parametrize(
    ("name", "case"),
    [(name, case) for name in PROGRAMS for case in program(name).CASES],
)
def test_seis_side(monkeypatch, cache, name, case):
    mod, size = small(monkeypatch, name)
    got = measure(mod, case, size, "seis", reps=2)
    engine = name in (
        "hash",
        "hypoinverse",
        "nonlinloc",
        "growclust",
        "hypodd",
        "isola",
        "surface",
        "specfem2d",
    )
    check_rows(got, reps=2, scopes=("call", "engine") if engine else ("call",))


@pytest.mark.parametrize(
    ("name", "case"),
    [(name, case) for name in ALWAYS for case in program(name).CASES]
    + [("pick", case) for case in ("classic", "recursive", "baer", "ar_aic")],
)
def test_original_side_of_the_installed_originals(monkeypatch, cache, name, case):
    mod, size = small(monkeypatch, name)
    check_rows(measure(mod, case, size, "original"))


class Recorder:
    """Stands in for a reference wrapper's entry point: records its
    arguments."""

    def __init__(self, result=None):
        self.calls = []
        self.result = result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result(*args) if callable(self.result) else self.result


@pytest.mark.parametrize(
    ("name", "entry", "case"),
    [
        ("hash", "focal_mechanisms", "focal_mechanisms"),
        ("hypoinverse", "locate", "locate"),
        ("nonlinloc", "locate", "locate"),
        ("growclust", "relocate", "relocate"),
        ("growclust", "relocate", "bootstrap"),
        ("hypodd", "relocate", "relocate"),
    ],
)
def test_original_side_of_the_reference_programs(monkeypatch, cache, name, entry, case):
    mod, size = small(monkeypatch, name)
    # (made first: NonLinLoc's comes from its reference wrapper, replaced next)
    inputs = mod.setup(case, size)
    record = Recorder()
    monkeypatch.setattr(mod.reference, entry, record)
    got = measure(mod, case, size, "original")
    check_rows(got, scopes=("call", "native"), untimed=("native",))
    # the warm-up and one repetition, on the inputs seis gets
    assert len(record.calls) == 2
    args, kwargs = record.calls[0]
    catalog = inputs[0].catalog if hasattr(inputs[0], "catalog") else inputs[0]
    assert args[0].events["event_id"].equals(catalog.events["event_id"])
    if name == "growclust":
        assert kwargs.keys() == {"differential_times", "n_bootstrap"}
        assert kwargs["n_bootstrap"] == mod.BOOTSTRAP[case]
        # the same differential times, keyword-only as in production
        assert kwargs["differential_times"].equals(inputs[1])


def test_original_side_of_isola(monkeypatch, cache):
    """isola_nocova gets the records and elementary seismograms seis gets."""
    mod, size = small(monkeypatch, "isola")
    inputs = mod.setup("moment_tensors", size)
    record = Recorder()
    monkeypatch.setattr(mod.reference, "invert", record)
    got = measure(mod, "moment_tensors", size, "original")
    check_rows(got, scopes=("call", "native"), untimed=("native",))
    assert len(record.calls) == 2
    args, kwargs = record.calls[0]
    assert args[0] is inputs[0] or np.array_equal(args[0], inputs[0])
    assert args[1].shape == (size, 3, 3, 6, 256)
    assert kwargs["mode"] == "deviatoric" and kwargs["shift_last"] == mod.SHIFTS


def test_original_side_of_hash_prints_no_planes(monkeypatch, cache):
    mod, size = small(monkeypatch, "hash")
    seen = []
    monkeypatch.setattr(
        mod.reference,
        "focal_mechanisms",
        lambda *a: seen.append(mod.reference.MAX_OUTPUT),
    )
    measure(mod, "focal_mechanisms", size, "original")
    assert seen == [0, 0]
    assert mod.reference.MAX_OUTPUT > 0


@pytest.mark.parametrize("case", ["dispersion", "sensitivity"])
def test_original_side_of_surface(monkeypatch, cache, case):
    """srfdis96 gets the model and periods seis gets; srfdrr96 runs after it
    for the derivatives, on what it found."""
    mod, size = small(monkeypatch, "surface")
    modes, partials = Recorder(result=lambda *args: (size, "modes")), Recorder()
    monkeypatch.setattr(mod.reference, "_modes", modes)
    monkeypatch.setattr(mod.reference, "_partials", partials)
    got = measure(mod, case, size, "original")
    check_rows(got, scopes=("call", "native"), untimed=("native",))
    _, model, periods, wave, n_modes, *_, group, _ = modes.calls[0][0]
    assert model.equals(mod.setup(case, size)) and periods is mod.PERIODS
    assert (wave, n_modes, group) == ("rayleigh", 2, case == "sensitivity")
    assert len(modes.calls) == 2
    assert len(partials.calls) == (2 if group else 0)
    if group:
        assert partials.calls[0][0][1:] == (
            "rayleigh",
            size,
            "modes",
            (2, 50),
            True,
            None,
        )


def test_original_side_of_specfem2d(monkeypatch, cache):
    """SPECFEM2D takes the steps seis takes, on seis's mesh."""
    mod, size = small(monkeypatch, "specfem2d")
    record = Recorder()
    monkeypatch.setattr(mod.reference, "seismograms", record)
    got = measure(mod, "simulate", size, "original")
    check_rows(got, scopes=("call", "native"), untimed=("native",))
    assert len(record.calls) == 2
    (mesh, [push], x, _), kwargs = record.calls[0]
    inputs = mod.setup("simulate", size)
    simulate, made = mod.sf2.simulate, []
    monkeypatch.setattr(
        mod.sf2, "simulate", lambda *a, **k: made.append(simulate(*a, **k))
    )
    measure(mod, "simulate", size, "seis")
    time = made[0].get_array("time")
    start = (time[0] - np.datetime64(0, "ns")) / np.timedelta64(1, "s")
    assert type(mesh) is type(inputs[0]) and len(x) == 100
    assert push["moment"] == (1.0, 1.0, 0.0)
    assert kwargs["n_steps"] == len(time)
    assert kwargs["step"] == pytest.approx(1 / mod.SAMPLING_RATE)
    assert -kwargs["lead"] == pytest.approx(start, abs=1e-6)


@pytest.mark.parametrize("case", ["0d", "1d"])
def test_original_side_of_octo(monkeypatch, cache, case):
    """seis's drop-in port stands in for PyOcto: the same API, n_threads
    accepted."""
    mod, size = small(monkeypatch, "octo")
    monkeypatch.setattr(mod.reference, "load", lambda: octo_port)
    check_rows(measure(mod, case, size, "original", threads=2))


def test_original_side_of_real(monkeypatch, cache):
    """REAL's files are written untimed, and REAL runs on them with the
    search seis runs."""
    mod, size = small(monkeypatch, "real")
    record = Recorder()
    monkeypatch.setattr(mod.reference, "run", record)
    got = measure(mod, "associate", size, "original", threads=2)
    check_rows(got, scopes=("call", "native"), untimed=("native",))
    (station, pickdir), kwargs = record.calls[0]
    assert station.is_file() and len(list(pickdir.iterdir())) == 2 * 16
    assert float(kwargs["D"].split("/")[-1]) == pytest.approx(40.0, abs=0.1)
    assert kwargs["threads"] == 2
    assert kwargs["R"] == "0.1/20.0/0.02/2.0/0/360/0.78"
    assert kwargs["V"] == "6.0/3.5" and kwargs["S"] == "3/0/8/0/0.5/0.1/1.2/0.0/0.5/4.0"


def test_original_side_of_filterpicker(monkeypatch, cache):
    mod, size = small(monkeypatch, "pick")
    record = Recorder(result=[])
    monkeypatch.setattr(mod.reference, "filterpicker110", record)
    check_rows(measure(mod, "filterpicker", size, "original"))
    assert len(record.calls) == 2 * size
    assert record.calls[0][0][1] == mod.RATE


def test_original_side_of_source(monkeypatch, cache):
    mod, size = small(monkeypatch, "source")
    record = Recorder()
    monkeypatch.setattr(mod.reference, "fit_records", record)
    check_rows(measure(mod, "fit", size, "original"))
    (records, first, noise), kwargs = record.calls[0]
    assert records.shape[0] == size and 0 <= noise < first
    assert kwargs["n"] == mod.N and kwargs["distance"] == mod.DISTANCE


@pytest.mark.parametrize("case", ["stretching", "mwcs", "wcc", "dtw"])
def test_original_side_of_dvv_is_timed_by_julia(monkeypatch, cache, case):
    mod, size = small(monkeypatch, "dvv")
    jobs = []

    def run(batch, repeat):
        jobs.append((batch, repeat))
        return [{"elapsed": 0.25 + k} for k in range(len(batch))]

    monkeypatch.setattr(mod.reference, "run", run)
    got = _harness.measure(mod, case, size, "original", 1, 3, 60.0, 1)
    # The first job compiles and is not recorded.
    assert [(r["repeat"], r["scope"], r["seconds"]) for r in got] == [
        (0, "native", 1.25),
        (1, "native", 2.25),
        (2, "native", 3.25),
    ]
    ((batch, repeat),) = jobs
    assert len(batch) == 4 and repeat == 1
    assert batch[0]["method"] == case and batch[0]["current"].shape[0] == size
    assert batch[0]["params"] == dict(lag_window=mod.LAG_WINDOW, **mod.PARAMS[case])


def test_a_script_times_itself_after_a_warm_up(monkeypatch):
    """The original's process gets the arrays and settings, and leaves out the
    first call and all that is before it."""
    script = """
import time

def prepare(given):
    assert given["x"].tolist() == [1.0, 2.0] and given["name"] == "a"
    time.sleep(0.2)
    return {"calls": 0}

def run(given):
    given["calls"] += 1
    print("not a result")
    time.sleep(0.2 if given["calls"] == 1 else 0.01)
"""
    python = program("_python")
    monkeypatch.setenv("SEIS_SOME_PYTHON", sys.executable)
    arrays, settings = {"x": np.array([1.0, 2.0])}, {"name": "a"}
    got = python.seconds("SEIS_SOME_PYTHON", script, arrays, settings, 3)
    assert len(got) == 3
    assert 0.01 <= min(r["native"] for r in got) < 0.2
    with pytest.raises(RuntimeError, match="the original failed"):
        python.seconds("SEIS_SOME_PYTHON", script, arrays, {"name": "b"}, 1)


def test_originals_in_environments_of_their_own(monkeypatch):
    python = program("_python")
    monkeypatch.delenv("SEIS_SOME_PYTHON", raising=False)
    assert python.missing("SEIS_SOME_PYTHON", "numpy", np.__version__) == (
        f"numpy {np.__version__} not found (set SEIS_SOME_PYTHON to its Python)"
    )
    monkeypatch.setenv("SEIS_SOME_PYTHON", sys.executable)
    assert python.missing("SEIS_SOME_PYTHON", "numpy", np.__version__) is None
    assert python.missing("SEIS_SOME_PYTHON", "numpy", "0") is not None
    assert python.version("SEIS_SOME_PYTHON", "no-such-package") is None
    monkeypatch.setenv("SEIS_SOME_PYTHON", "/no/such/python")
    assert python.version("SEIS_SOME_PYTHON", "numpy") is None


@pytest.mark.parametrize("name", ["satsi", "etas"])
def test_missing_environments(monkeypatch, name):
    mod = program(name)
    monkeypatch.delenv(mod.VARIABLE, raising=False)
    assert mod.missing().endswith(f"(set {mod.VARIABLE} to its Python)")


@pytest.mark.parametrize(
    ("name", "case"), [("satsi", "tensor"), ("satsi", "field"), ("etas", "fit")]
)
def test_original_side_of_python_programs(monkeypatch, cache, name, case):
    """The originals get the mechanisms or events that seis gets."""
    mod, size = small(monkeypatch, name)
    record = Recorder(result=[{"native": 0.5}])
    monkeypatch.setattr(mod._python, "seconds", record)
    got = measure(mod, case, size, "original", threads=3)
    assert got == [{"repeat": 0, "scope": "native", "seconds": 0.5}]
    ((variable, script, arrays, settings, reps), _) = record.calls[0]
    assert (variable, reps) == (mod.VARIABLE, 1)
    compile(script, name, "exec")
    inputs = mod.setup(case, size)
    if name == "etas":
        assert np.array_equal(arrays["magnitude"], inputs[0]["events"]["magnitude"])
        assert settings["mc"] == mod.COMPLETENESS
    else:
        assert np.array_equal(arrays["strike"], inputs[0][0])
        assert len(arrays["pairs"]) == (0 if case == "tensor" else 4)
        assert settings["parameters"]["num_cpus"] == 3
        assert settings["parameters"]["nboot"] == 5


def test_nonlinloc_searches_the_originals_volume_without_it(monkeypatch, cache):
    """The search grid and projection come from the original's control
    file, which the reference wrapper writes without running anything."""
    monkeypatch.setenv("SEIS_BIN_DIR", str(cache / "empty"))
    mod = program("nonlinloc")
    ds, projection, (shape, origin, spacing) = mod.setup("locate", 3)
    assert len(ds.catalog.events) == 3
    assert spacing == (1000.0, 1000.0, 1000.0)
    assert all(n > 10 for n in shape) and origin[2] < 0
    assert projection.to_string().startswith("aeqd")


def write_programs(folder: Path, *names: str) -> Path:
    folder.mkdir()
    for name in names:
        path = folder / reference_programs._executable_name(name)
        path.write_text("")
        path.chmod(0o755)
    return folder


@pytest.mark.parametrize(
    ("name", "binaries"),
    [
        ("hash", ["hash_seis"]),
        ("hypoinverse", ["hyp2000"]),
        ("nonlinloc", ["Vel2Grid", "Grid2Time", "NLLoc"]),
        ("growclust", ["growclust"]),
        ("hypodd", ["ph2dt", "hypoDD"]),
        ("isola", ["isola_nocova"]),
        ("surface", ["srfdis96", "srfdrr96"]),
        ("specfem2d", ["xmeshfem2D", "xspecfem2D"]),
        ("real", ["REAL"]),
    ],
)
def test_missing_reference_programs(monkeypatch, tmp_path, name, binaries):
    mod = program(name)
    monkeypatch.setenv("SEIS_BIN_DIR", str(write_programs(tmp_path / "none")))
    assert mod.missing() == f"{', '.join(binaries)} not found (set SEIS_BIN_DIR)"
    found = write_programs(tmp_path / "all", *binaries)
    monkeypatch.setenv("SEIS_BIN_DIR", str(found))
    if os.name != "nt":  # (an empty file is not a Windows program)
        assert mod.missing() is None


@pytest.mark.parametrize(
    ("name", "attribute", "message"),
    [
        (
            "octo",
            "available",
            "pyocto 0.2.2 is not installed (pip install pyocto==0.2.2)",
        ),
        (
            "source",
            "available",
            "sourcespec is not installed (pip install sourcespec==1.8 six)",
        ),
    ],
)
def test_missing_python_originals(monkeypatch, name, attribute, message):
    mod = program(name)
    monkeypatch.setattr(mod.reference, attribute, lambda: False)
    assert mod.missing() == message
    monkeypatch.setattr(mod.reference, attribute, lambda: True)
    assert mod.missing() is None


def test_missing_filterpicker_concerns_its_case_only(monkeypatch):
    mod = program("pick")
    monkeypatch.setattr(mod.reference, "have_filterpicker110", lambda: False)
    assert mod.missing_case("filterpicker").startswith("filterpicker is not installed")
    assert mod.missing_case("classic") is None
    monkeypatch.setattr(mod.reference, "have_filterpicker110", lambda: True)
    assert mod.missing_case("filterpicker") is None


@pytest.mark.parametrize(
    ("julia", "project", "missing"),
    [(None, "p", True), ("j", None, True), ("j", "p", False)],
)
def test_missing_seisdvv(monkeypatch, julia, project, missing):
    mod = program("dvv")
    monkeypatch.setattr(mod.reference, "julia", lambda: julia)
    monkeypatch.setattr(mod.reference, "project", lambda: project)
    if missing:
        assert mod.missing().startswith(
            "SeisDvv.jl is not set up (SEIS_SEISDVV_PROJECT"
        )
    else:
        assert mod.missing() is None


def test_inputs_are_shared_through_the_cache(monkeypatch, cache):
    from seis.benchmark._programs import _data

    made = []
    assert _data.cached("k", lambda: made.append(1) or [1, 2]) == [1, 2]
    assert _data.cached("k", lambda: made.append(1) or [3]) == [1, 2]
    assert made == [1] and (cache / "k.pkl").is_file()
    monkeypatch.delenv("SEIS_BENCH_CACHE")
    assert _data.cached("k", lambda: [3]) == [3]


def test_the_waveform_generators():
    """The streams and pieces that the waveform cases time."""
    mod = program("waveform")
    st = mod.make_stream(2, 3000)
    pieces = mod.pieces(st)
    assert len(pieces) == 6 and sum(t.stats.npts for t in pieces) > 2 * 3000
    assert np.allclose(st[0].data, mod.make_stream(2, 3000)[0].data)


def test_the_octo_generator_keeps_only_detected_events():
    """PyOcto's generator: events with fewer than 4 stations with both
    phases, or 10 picks, are drawn again; false picks are added."""
    mod = program("octo")
    table = SimpleNamespace(interpolate=lambda d, z, phase: np.hypot(d, z) / 6000.0)
    stations, picks = mod.generate("deep", 40, 0.5, seed=1, table=table)
    assert len(stations) == 160
    true = picks[picks["event"] >= 0]
    assert sorted(set(true["event"])) == list(range(40))
    both = true.groupby(["event", "station"])["phase"].nunique()
    assert (both.eq(2).groupby("event").sum() >= 4).all()
    assert len(picks) - len(true) == int(0.5 * len(true))
    assert picks["time"].is_monotonic_increasing
