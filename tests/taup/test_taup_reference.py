"""
seis.taup against ObsPy's TauP (the oracle it is a port of), against the
TauP Java output and the ak135 tables of Kennett that ship with ObsPy's
tests, and against TauP's published tables.

Tolerances:

- ObsPy: the same algorithm in float64, with the same sampling and the same
  root finder (scipy's brentq, ported exactly), so on x86-64 the results
  agree to the last bits (measured: at most 6e-12 s in time, 5e-10
  relative in ray parameter over the grids below). The tests allow 1e-7 s,
  1e-8 relative and 1e-6 degrees there, far tighter than ObsPy's own 1e-3 s
  or relative 1e-4. On other machines (the linux-aarch64 CI runner) ObsPy's
  arithmetic differs in the last bits, so brentq, which stops within
  0.1 s/rad of the ray parameter (ObsPy's tolerance), can stop at another
  one (measured: 2e-7 relative, 1.3e-6 degrees, and 1.6e-5 s for S in a
  two-layer planet, where the time is less flat in the ray parameter).
  There the tests allow ObsPy's own tolerances, 1e-3 s and relative 1e-4,
  and 0.01 degrees.
- TauP Java's printed output: rounded to 0.01 s, 0.001 s/deg and 0.01
  degrees, and computed by TauP Java's own model build: ObsPy's test
  tolerances (0.02 s, 0.02 s/deg, 0.2 degrees).
- Kennett's ak135 tables: the TauP Java and ObsPy test suites' tolerances
  (0.07 s and 0.11 s/deg), which cover the tables' rounding and
  interpolation.
"""

from __future__ import annotations

import contextlib
import io
import math
import platform
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import obspy.taup
import pytest
from obspy.taup.taup_create import build_taup_model

from seis import taup
from seis.taup.compat import TauPyModel

DATA = Path(obspy.taup.__file__).parent / "tests" / "data"
SAME_ARITHMETIC = platform.machine().lower() in ("x86_64", "amd64")
TIME_TOL = 1e-7 if SAME_ARITHMETIC else 1e-3
RAY_PARAM_RTOL = 1e-8 if SAME_ARITHMETIC else 1e-4
ANGLE_TOL = 1e-6 if SAME_ARITHMETIC else 1e-2
JAVA = DATA / "TauP_test_data"

#: Phases with every kind of branch: depth phases, core phases,
#: reflections at named and unnamed depths, conversions, head and
#: diffracted waves, kmps.
SPECIAL = [
    "Pdiff",
    "Sdiff",
    "PKiKP",
    "PKIKP",
    "2kmps",
    "5.5kmps",
    "P410s",
    "Pv410P",
    "PvmP",
    "p^410P",
    "Pg",
    "Sg",
    "Pn",
    "Sn",
    "PcP",
    "ScS",
    "PKKP",
    "SKKS",
    "PKJKP",
    "SKJKS",
    "Ped",
    "Sed",
    "PmP",
    "SmS",
    "pPdiff",
    "sPKP",
    "P^410P",
    "PKPPKP",
    "S^410S",
    "Pb",
]


def _by_phase(arrivals):
    """name: arrivals of that name by time."""
    out = defaultdict(list)
    for a in arrivals:
        out[a.name].append(a)
    return {k: sorted(v, key=lambda a: a.time) for k, v in out.items()}


def _assert_same(ours, theirs, where):
    """The arrivals of ObsPy and seis, per phase name and time (the order of
    arrivals of exactly equal times may differ)."""
    a, b = _by_phase(ours), _by_phase(theirs)
    assert {k: len(v) for k, v in a.items()} == {k: len(v) for k, v in b.items()}, where
    for name in a:
        for x, y in zip(a[name], b[name], strict=True):
            assert x.purist_name == y.purist_name, where
            assert abs(x.time - y.time) <= TIME_TOL, (where, name, x.time, y.time)
            rp = (x.ray_param, y.ray_param)
            assert math.isclose(*rp, rel_tol=RAY_PARAM_RTOL, abs_tol=1e-9), (where, rp)
            assert abs(x.takeoff_angle - y.takeoff_angle) <= ANGLE_TOL, (where, name)
            assert abs(x.incident_angle - y.incident_angle) <= ANGLE_TOL, (where, name)
            assert abs(x.purist_dist - y.purist_dist) <= 1e-12, (where, name)


@pytest.mark.filterwarnings("ignore::seis.warnings.PhaseSkippedWarning")
@pytest.mark.parametrize(
    ("name", "phases", "sources", "receivers"),
    [
        ("iasp91", ["ttall"], [0.0, 35.0, 410.5, 700.0], [0.0]),
        ("ak135", ["ttall", "Pdiff", "Sdiff"], [0.0, 20.0, 660.0, 3000.0], [35.0]),
        ("prem", SPECIAL, [0.0, 15.0, 120.0], [0.0, 10.0]),
    ],
)
def test_obspy_grid(name, phases, sources, receivers):
    """A grid of depths and distances (every 6.5 degrees) in each bundled
    model; prem with the special phases."""
    ours, theirs = TauPyModel(name), obspy.taup.TauPyModel(name)
    for s in sources:
        for r in receivers:
            for d in np.arange(0.0, 180.1, 6.5):
                where = (name, s, r, d)
                a = ours.get_travel_times(s, d, phases, receiver_depth_in_km=r)
                b = theirs.get_travel_times(s, d, phases, receiver_depth_in_km=r)
                _assert_same(a, b, where)


def _quiet(f, *args, **kwargs):
    """``f(...)`` without warnings or printed lines (ObsPy prints the phases
    a model cannot have)."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def test_obspy_dense_first_arrivals():
    """A dense grid of first arrivals (TauP's ttp and tts groups) of iasp91
    from `travel_time_table()`, against ObsPy."""
    theirs = obspy.taup.TauPyModel("iasp91")
    step = 111194.92664455873 * 3.25  # (3.25 degrees)
    table = taup.travel_time_table(
        grid_spacing=step, max_distance=55 * step, max_depth=700000.0
    )
    depths = table.depth.values
    assert len(depths) == 3 and depths[1] > 0  # (0, 361 and 723 km)
    compared = 0
    for p, group in (("P", "ttp"), ("S", "tts")):
        t = table.sel(phase=p)
        for i, d in enumerate(t.distance.values):
            for j, z in enumerate(depths):
                deg = math.degrees(d / 6371000.0)
                ref = _quiet(theirs.get_travel_times, z / 1000.0, deg, [group])
                assert abs(t.time.values[i, j] - ref[0].time) <= TIME_TOL
                assert (
                    abs(t.takeoff_angle.values[i, j] - ref[0].takeoff_angle)
                    <= ANGLE_TOL
                )
                want = ref[0].ray_param / 6371000.0
                assert math.isclose(
                    t.ray_parameter.values[i, j],
                    want,
                    rel_tol=RAY_PARAM_RTOL,
                    abs_tol=1e-15,
                )
                compared += 1
    assert compared == 2 * table.sizes["distance"] * 3


def _built(tmp_path, model):
    """A model file of ObsPy's test data, and ObsPy's build of it."""
    path = tmp_path / model
    path.write_text((DATA / model).read_text())
    _quiet(build_taup_model, str(path), output_folder=str(tmp_path))
    return path, tmp_path / (path.name.split(".")[0] + ".npz")


@pytest.mark.parametrize(
    "model",
    ["2_layer_model.tvel", "5_layer_model.tvel", "fruit.nd", "high_slowness_crust.nd"],
)
def test_obspy_user_models(tmp_path, model):
    """Models built from files: ObsPy's test models (planets of two and
    five layers, a 'fruit' with odd discontinuities, a crust with a
    low-velocity zone)."""
    path, built = _built(tmp_path, model)
    ours, theirs = TauPyModel(str(path)), obspy.taup.TauPyModel(str(built))
    phases = ["P", "S", "PP", "p", "s", "PcP", "Pn", "PmP", "PKP", "PKIKP", "SKS"]
    for s in (0.0, 10.0, 50.0):
        for d in (1.0, 10.0, 45.0, 120.0):
            a = _quiet(ours.get_travel_times, s, d, phases)
            b = _quiet(theirs.get_travel_times, s, d, phases)
            _assert_same(a, b, (model, s, d))


def test_obspy_fluid_inner_core(tmp_path):
    """PREM with a fluid inner core: S slowness 0/0 at the centre, where
    ObsPy's `create_from_vlayer` moves the bottom depth (PORTING.md); the
    S layers of fluids are not used, so the arrivals agree."""
    lines, inner = [], False
    for line in (
        (Path(obspy.taup.__file__).parent / "data" / "prem.nd").read_text().splitlines()
    ):
        inner = inner or line.strip() == "inner-core"
        fields = line.split()
        if inner and len(fields) >= 3:
            fields[2] = "0.0"
        lines.append(" ".join(fields))
    path = tmp_path / "fluidcore.nd"
    path.write_text("\n".join(lines) + "\n")
    _quiet(build_taup_model, str(path), output_folder=str(tmp_path))
    ours = TauPyModel(str(path))
    theirs = obspy.taup.TauPyModel(str(tmp_path / "fluidcore.npz"))
    for d in (30.0, 100.0, 170.0):
        a = _quiet(ours.get_travel_times, 100.0, d, ["ttall"])
        b = _quiet(theirs.get_travel_times, 100.0, d, ["ttall"])
        _assert_same(a, b, ("fluid core", d))


# ----------------------------------------------------------- published tables


def _taup_output(path):
    """The arrivals of a TauP Java stdout capture, by (distance, depth)."""
    out = defaultdict(list)
    for line in path.read_text().splitlines():
        parts = line.replace("=", "").replace("*", "").split()
        try:
            values = [float(v) for v in parts[:2]]
        except ValueError:
            continue
        if len(parts) != 9:
            continue
        out[tuple(values)].append(
            {
                "name": parts[2],
                "time": float(parts[3]),
                "p": float(parts[4]),
                "takeoff": float(parts[5]),
                "incident": float(parts[6]),
                "purist": float(parts[7]),
                "purist_name": parts[8],
            }
        )
    return out


def _assert_like_java(arrivals, expected, where):
    """ObsPy's comparison with TauP Java's printed output (its tolerances):
    sorted by rounded time, ray parameter and name."""
    arrivals = sorted(
        arrivals,
        key=lambda a: (round(a.time, 2), round(a.ray_param_sec_degree, 3), a.name),
    )
    expected = sorted(expected, key=lambda e: (e["time"], e["p"], e["name"]))
    assert len(arrivals) == len(expected), where
    for a, e in zip(arrivals, expected, strict=True):
        if a.time == 0.0:
            continue  # (the other values of a zero time are undefined)
        assert a.name == e["name"], where
        assert abs(a.time - e["time"]) < 2e-2, where
        assert abs(a.ray_param_sec_degree - e["p"]) < 2e-2, where
        assert abs(a.takeoff_angle - e["takeoff"]) < 2e-1, where
        assert abs(a.incident_angle - e["incident"]) < 2e-1, where
        assert abs(a.purist_distance - e["purist"]) < 2e-2, where
        assert a.purist_name == e["purist_name"], where


@pytest.mark.parametrize(
    ("model", "file", "phases", "receiver"),
    [
        ("iasp91", "java_tauptime_testoutput", None, 0.0),
        ("iasp91", "taup_time_-h_10_-ph_ttall_-deg_35", ["ttall"], 0.0),
        ("ak135", "taup_time_-h_10_-ph_ttall_-deg_35_-mod_ak135", ["ttall"], 0.0),
        ("iasp91", "taup_time_-h_10_-ph_P_-deg_35", ["P"], 0.0),
        ("iasp91", "buried_receivers.txt", ["P", "PP", "S"], 50.0),
        (
            "iasp91",
            "underside_reflections.txt",
            ["P", "PP", "P^410P", "P^660P", "P^300P", "P^400P", "P^500P", "P^600P"],
            0.0,
        ),
    ],
)
def test_taup_java_output(model, file, phases, receiver):
    """TauP Java's own output, shipped with ObsPy's tests (depths 0 to
    2889 km, distances 0 to 180 degrees, all of TauP's phases)."""
    expected = _taup_output(JAVA / file)
    names = phases or sorted({e["name"] for v in expected.values() for e in v})
    m = TauPyModel(model)
    for (distance, depth), want in expected.items():
        got = m.get_travel_times(depth, distance, names, receiver_depth_in_km=receiver)
        _assert_like_java(got, want, (file, distance, depth))


@pytest.mark.parametrize(
    ("file", "phases"),
    [
        ("ak135_P_deep.txt", ["p", "Pdiff", "P"]),
        ("ak135_P_shallow.txt", ["p", "Pdiff", "P"]),
        ("ak135_PcP.txt", ["PcP"]),
        ("ak135_PKIKP.txt", ["PKIKP"]),
        ("ak135_S_deep.txt", ["s", "S", "Sdiff"]),
        ("ak135_S_shallow.txt", ["s", "S", "Sdiff"]),
        ("ak135_ScP.txt", ["ScP"]),
        ("ak135_ScS.txt", ["ScS"]),
    ],
)
def test_kennett_ak135_tables(file, phases):
    """Every entry of Kennett's ak135 tables (ObsPy and TauP Java test a
    random tenth), first arrivals through `travel_time_table()`'s machinery
    (`travel_times_arrays()`)."""
    with open(JAVA / file, "rb") as fh:
        depths = [float(v) for v in fh.readline().split()]
        data = np.genfromtxt(fh)
    distance = data[:, 0]
    minutes_seconds = data[:, 1 : -len(depths)]
    time = minutes_seconds[:, ::2] * 60.0 + minutes_seconds[:, 1::2]
    ray_param = data[:, -len(depths) :]
    sd = np.tile(np.array(depths) * 1000.0, len(distance))
    d = np.repeat(np.radians(distance) * 6371000.0, len(depths))
    r = taup.travel_times_arrays(sd, d, phases=phases, velocity_model="ak135")
    first = {}
    for k, t, p in zip(r["index"], r["time"], r["ray_parameter"], strict=True):
        first.setdefault(int(k), (t, p * 6371000.0 * math.pi / 180.0))
    n = 0
    for k, (t, p) in enumerate(zip(time.ravel(), ray_param.ravel(), strict=True)):
        if t == 0.0:
            continue  # (no arrival in the table)
        got_t, got_p = first[k]
        assert abs(got_t - t) < 0.07, (file, k)
        assert abs(got_p - p) < 0.11, (file, k)
        n += 1
    assert n > 100


@pytest.mark.parametrize("model", ["iasp91", "ak135"])
def test_surface_wave_tables(model):
    """kmps phases (surface-wave speeds) against TauP Java's table."""
    m = TauPyModel(model)
    for line in (JAVA / f"{model}_surface_waves_table.txt").read_text().splitlines():
        _, distance, depth, phase, time, ray_param, _, _ = line.split()
        arrivals = m.get_travel_times(float(depth), float(distance), [phase])
        best = min(
            arrivals,
            key=lambda a: (
                abs(a.time - float(time)),
                abs(a.ray_param_sec_degree - float(ray_param)),
            ),
        )
        assert round(best.time, 2) == round(float(time), 2)
        assert round(best.ray_param_sec_degree, 2) == round(float(ray_param), 2)


def test_sample_ttimes_tables():
    """The iasp91 and ak135 sample tables of ObsPy's tests (the ttimes
    program's output for sources at 611 and 300 km, ak135's at others):
    every listed arrival within 0.05 s (the tables' own interpolation)."""
    for model in ("iasp91", "ak135"):
        rows, depth, distance = [], None, None
        for line in (DATA / f"sample_ttimes_{model}.lst").read_text().splitlines():
            if line.strip().startswith("Source Depth"):
                depth, distance = float(line.split(":")[1]), None
                continue
            parts = line.split()
            if len(parts) == 8 and "." in parts[0]:  # a distance's first row
                distance = float(parts[0])
                parts = parts[1:]
            if len(parts) in (6, 7) and distance is not None:
                if len(parts) == 7:
                    parts = parts[1:]  # (an arrival number; none for a repeat)
                rows.append((depth, distance, parts[0], float(parts[1])))
        assert len(rows) > 30
        m = TauPyModel(model)
        for depth, distance, phase, time in rows:
            got = [a.time for a in m.get_travel_times(depth, distance, [phase])]
            assert got and min(abs(t - time) for t in got) < 0.05, (
                model,
                depth,
                distance,
                phase,
            )
