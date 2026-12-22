"""The ``seis._seis.hash`` bindings: zero copy, validation, fuzzing and
thread-count determinism."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from collections import Counter

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import common
from seis._seis import hash as _hash
from shared import SAMPLE_SEED, Draws, run_with_threads, slow

from seis.core import channel_table
from seis.examples import make_synthetic, radiation
from seis.source import double_couple_tensor
from seis.source.hash import LIMITS, TakeoffTable, focal_mechanisms_arrays
from seis.test import assert_runs_on_seis_pool

# Depths (m) and velocities (m/s) of a profile, and a small table grid (m).
LAYERS = (
    np.array([0.0, 4000.0, 4000.0, 15000.0, 15000.0, 200000.0]),
    np.array([5000.0, 5000.0, 6000.0, 6000.0, 6600.0, 6600.0]),
)
SMALL_GRID = dict(
    max_depth=20000.0,
    max_distance=60000.0,
    depth_spacing=4000.0,
    distance_spacing=4000.0,
    n_rays=300,
)


def polarities(azimuth, takeoff, mechanism):
    """First-motion polarities (QuakeML takeoff angles)."""
    tensor = double_couple_tensor(*mechanism, 1.0)
    p = [radiation(tensor, a, t)[0] for a, t in zip(azimuth, takeoff, strict=True)]
    return np.where(np.array(p) > 0, 1, -1).astype(np.int64)


def events(n_events=3, n_obs=16, seed=0):
    """Polarities of a 30/60/90 mechanism with given rays."""
    rng = np.random.default_rng(seed)
    n = n_events * n_obs
    az = rng.uniform(0, 360, n)
    takeoff = rng.uniform(5, 175, n)
    return dict(
        azimuth=az,
        distance=rng.uniform(1, 100, n) * 1000.0,
        polarity=polarities(az, takeoff, (30.0, 60.0, 90.0)),
        impulsive=rng.uniform(size=n) < 0.7,
        offsets=np.arange(0, n + 1, n_obs, dtype=np.int64),
        takeoff=takeoff,
        azimuth_sigma=np.full(n, 5.0),
        takeoff_sigma=np.full(n, 10.0),
    )


@pytest.fixture(scope="module")
def table():
    return TakeoffTable(*LAYERS, **SMALL_GRID)


def run(**kw):
    return _hash.focal_mechanisms(**kw)


def strided(a):
    """A non-contiguous view of a copy of ``a``."""
    view = np.repeat(a, 2)[::2]
    assert not view.flags.c_contiguous
    return view


def test_inputs_reach_rust_without_copies(table):
    """The addresses Rust read are those of the caller's arrays, strided
    ones included, through the public array API."""
    ev = events(n_events=2, n_obs=12)
    ev["log_sp_ratio"] = np.zeros(24)
    ev["random_stream"] = np.array([5, 9], np.int64)
    for arrays in (ev, {k: strided(v) for k, v in ev.items()}):
        out = focal_mechanisms_arrays(**arrays, n_trials=2, _debug_input_addresses=True)
        seen = out["_input_addresses"]
        assert set(seen) == set(arrays)
        for key, value in arrays.items():
            assert seen[key] == value.ctypes.data, key
    by_tables = {
        k: v
        for k, v in ev.items()
        if k not in ("takeoff", "azimuth_sigma", "takeoff_sigma")
    }
    by_tables["depth"] = np.array([5000.0, 9000.0])
    by_tables["depth_sigma"] = np.array([1000.0, 1000.0])
    out = focal_mechanisms_arrays(
        **by_tables, tables=[table], n_trials=2, _debug_input_addresses=True
    )
    for key, value in by_tables.items():
        assert out["_input_addresses"][key] == value.ctypes.data, key
    assert "_input_addresses" not in focal_mechanisms_arrays(**ev, n_trials=1)


def test_misaligned_or_odd_strided_inputs_are_rejected(table):
    """A field of a structured array is neither aligned nor strided in
    whole float64 items; reading it as one would give garbage."""
    ev = events(n_events=1, n_obs=12)
    record = np.zeros(12, dtype=[("tag", "u1"), ("az", "f8")])
    record["az"] = ev["azimuth"]
    for key in ("azimuth", "takeoff", "distance"):
        bad = dict(ev, **{key: record["az"]})
        with pytest.raises(ValueError, match=rf"np\.ascontiguousarray\({key}\)"):
            run(**bad)
    packed = np.zeros(12, dtype=[("tag", "u1"), ("pol", "i8")])
    with pytest.raises(ValueError, match="polarity"):
        run(**dict(ev, polarity=packed["pol"]))
    with pytest.raises(ValueError, match="ascontiguousarray"):
        table.takeoff(record["az"], np.zeros(12))
    with pytest.raises(ValueError, match="ascontiguousarray"):
        TakeoffTable(np.zeros(12, dtype=[("t", "u1"), ("d", "f8")])["d"], np.ones(12))
    # The public API passes such arrays on unchanged: same error.
    with pytest.raises(ValueError, match="ascontiguousarray"):
        focal_mechanisms_arrays(**dict(ev, azimuth=record["az"]))


def test_outputs_are_moved_not_copied():
    out = run(**events(), n_trials=3)
    assert set(out) >= {"status", "strike", "acceptable_event", "used_takeoff"}
    for key, arr in out.items():
        assert arr.flags.owndata is False, key
        assert arr.base is not None, key


def test_table_arrays(table):
    for arr in (table.depths, table.distances):
        assert arr.flags.owndata is False
        assert arr.base is table
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 1.0
    # Angles are converted to QuakeML's convention on each access.
    angles = table.angles
    assert angles.shape == (len(table.distances), len(table.depths))
    assert angles.flags.owndata is False and angles.base is not None
    assert angles[0, 0] == 180.0
    assert np.nanmax(angles) <= 180.0 and np.nanmin(angles) >= 0.0
    depths = table.depths
    del table
    assert depths[-1] == 20000.0


def test_tables_source(table):
    ev = events(n_events=3, n_obs=14)
    for key in ("takeoff", "azimuth_sigma", "takeoff_sigma"):
        ev.pop(key)
    ev["distance"] = ev["distance"] * 0.5
    out = run(
        **ev,
        tables=[table, table],
        depth=np.array([5000.0, 19500.0, 200.0]),
        depth_sigma=np.array([1000.0, 2000.0, 3000.0]),
        n_trials=6,
    )
    assert len(out["status"]) == 3
    # The deep event's perturbed depths leave the 20000 m table, the shallow
    # one's go above the surface.
    assert out["n_depth_below_table"][1] > 0
    assert out["n_depth_above_table"][2] > 0
    assert out["n_depth_below_table"][0] == out["n_depth_above_table"][0] == 0


def test_validation(table):
    ev = events()
    bad = [
        dict(ev, azimuth=ev["azimuth"][1:]),
        dict(ev, offsets=np.array([0, 5], np.int64)),
        dict(ev, offsets=np.array([0, 30, 20, 48], np.int64)),
        dict(
            ev,
            offsets=np.broadcast_to(np.zeros(1, np.int64), (LIMITS["max_events"] + 2,)),
        ),
        dict(ev, random_stream=np.zeros(2, np.int64)),
        dict(ev, n_trials=-1),
        dict(ev, n_trials=0),
        dict(ev, seed=-1),
        dict(ev, min_observations=-3),
        dict(ev, bad_fraction=np.nan),
        dict(ev, grid_spacing=0.0),
        dict(ev, use_sp_ratios=True),
        dict(ev, tables=[table]),
        {k: v for k, v in ev.items() if k != "takeoff_sigma"},
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            run(**kw)
    with pytest.raises(TypeError):
        run(**dict(ev, polarity=ev["polarity"].astype(np.int8)))
    with pytest.raises(ValueError, match="one-dimensional"):
        focal_mechanisms_arrays(**dict(ev, azimuth=ev["azimuth"].reshape(3, 16)))
    with pytest.raises(ValueError):
        TakeoffTable(*LAYERS, n_rays=-1)
    with pytest.raises(ValueError):
        TakeoffTable(LAYERS[0], LAYERS[1][:-1])
    with pytest.raises(ValueError, match=r"starts at -2000 m, above the model's first"):
        TakeoffTable(*LAYERS, min_depth=-2000.0)
    with pytest.raises(ValueError, match="grid 0 to 1000 m by 0 m must be finite"):
        TakeoffTable(*LAYERS, max_depth=1000.0, depth_spacing=0.0)
    with pytest.raises(ValueError, match="grid 0 to 1000 m by 2000 m must have 2 to"):
        TakeoffTable(*LAYERS, max_depth=1000.0, depth_spacing=2000.0)
    with pytest.raises(ValueError, match="depth has 3 elements but distance has 2"):
        table.takeoff(np.zeros(2), np.zeros(3))
    # Lookups are allocated per row: inputs that are all broadcast cannot ask
    # for more than common.MAX_ROWS.
    many = np.broadcast_to(np.zeros(1), common.MAX_ROWS + 1)
    with pytest.raises(ValueError, match="must be at most"):
        table.takeoff(many, many)
    # The km copies of metre inputs are checked first: broadcast inputs
    # (no memory of their own) cannot ask for an allocation beyond the limits
    with pytest.raises(ValueError, match="must be at most"):
        TakeoffTable(many, many)
    with pytest.raises(ValueError, match="must be at most"):
        run(**dict(ev, azimuth=many, distance=many))
    per_event = np.broadcast_to(np.zeros(1), LIMITS["max_events"] + 1)
    for name in ("depth", "depth_sigma"):
        with pytest.raises(ValueError, match=f"length of {name}: must be at most"):
            run(**dict(ev, **{name: per_event}))
    # With an array in memory, broadcasting the other input is fine.
    distance = np.linspace(0.0, 100000.0, 5)
    for depth in (np.broadcast_to(10000.0, 5), np.full(5, 10000.0)):
        angle, kind = table.takeoff(distance, depth)
        assert angle.shape == kind.shape == (5,)
    np.testing.assert_array_equal(
        table.takeoff(distance, np.broadcast_to(10000.0, 5))[0],
        table.takeoff(distance, np.full(5, 10000.0))[0],
    )


@slow  # needs about 1.3 GB
def test_takeoff_takes_any_number_of_lookups_in_memory(table):
    """
    Arrays in memory are not limited: a 6000 x 6000 mesh, flattened, also
    with the depth broadcast.
    """
    mesh = np.meshgrid(np.linspace(0, 120e3, 6000), np.linspace(0, 25e3, 6000))
    distance, depth = (a.ravel() for a in mesh)
    del mesh
    assert distance.size > common.MAX_ROWS
    angle, kind = table.takeoff(distance, depth)
    assert angle.shape == kind.shape == distance.shape
    k = 1234567
    one = table.takeoff(distance[k : k + 1], depth[k : k + 1])
    assert (angle[k], kind[k]) == (one[0][0], one[1][0])
    del angle, kind
    flat = np.broadcast_to(depth[k], distance.shape)
    angle, kind = table.takeoff(distance, flat)
    assert (angle[k], kind[k]) == (one[0][0], one[1][0])


def test_invalid_observation_fails_only_its_event():
    ev = events()
    ev["takeoff"][20] = np.nan
    out = run(**ev, n_trials=2)
    assert list(out["status"])[1] == 4
    assert out["invalid_observation"][1] == 20
    assert out["status"][0] != 4 and out["status"][2] != 4
    assert out["invalid_observation"][0] == -1


# Hypothesis: valid inputs (polarities of a random mechanism) that solve,
# then at most one perturbation, which must either keep the call valid
# (bad values fail only their event) or raise ValueError.

FUZZ_TABLE = TakeoffTable(*LAYERS, **SMALL_GRID)
PER_EVENT = ("depth", "depth_sigma", "random_stream")
SPECIAL = [np.nan, np.inf, -np.inf, -1.0, 1e300]


@st.composite
def inputs(draw):
    return build_inputs(Draws(draw=draw))


def build_inputs(d: Draws):
    """A fuzz case of the arrays binding: (perturbation, keyword arguments)."""
    rng = np.random.default_rng(d.integer(0, 2**32 - 1))
    n_events = d.integer(1, 4)
    counts = [d.integer(10, 24) for _ in range(n_events)]
    n = sum(counts)
    mech = (rng.uniform(0, 360), rng.uniform(10, 90), rng.uniform(-180, 180))
    use_tables = d.boolean()
    kw = dict(
        azimuth=rng.uniform(0, 360, n),
        distance=rng.uniform(0.5, 55.0, n) * 1000.0,
        impulsive=rng.uniform(size=n) < 0.8,
        offsets=np.cumsum([0, *counts]).astype(np.int64),
    )
    if use_tables:
        depth = rng.uniform(1.0, 19.0, n_events) * 1000.0
        per_obs = np.repeat(depth, counts)
        takeoff, _ = FUZZ_TABLE.takeoff(kw["distance"], per_obs)
        kw.update(
            tables=[FUZZ_TABLE] * d.integer(1, 2),
            depth=depth,
            depth_sigma=rng.uniform(0.0, 2.0, n_events) * 1000.0,
        )
    else:
        takeoff = rng.uniform(0, 180, n)
        kw.update(
            takeoff=takeoff,
            azimuth_sigma=rng.uniform(0, 5, n),
            takeoff_sigma=rng.uniform(0, 5, n),
        )
    kw["polarity"] = polarities(kw["azimuth"], takeoff, mech)
    if d.boolean():
        tensor = double_couple_tensor(*mech, 1.0)
        sp = np.zeros(n)
        for i in range(0, n, 4):
            p, s = radiation(tensor, kw["azimuth"][i], takeoff[i])
            kw["polarity"][i] = 0
            sp[i] = np.log10(max(s, 1e-3) / max(abs(p), 1e-3))
        kw["log_sp_ratio"] = sp
        kw["use_sp_ratios"] = d.boolean()
    if d.boolean():
        kw["random_stream"] = rng.integers(-(2**62), 2**62, n_events)
    kw["n_trials"] = d.integer(1, 4)
    kw["grid_spacing"] = d.choice([10.0, 15.0, 20.0])
    kw["max_mechanisms"] = d.integer(1, 60)
    kw["max_output"] = d.integer(0, 5)
    kw["min_observations"] = d.integer(1, 8)
    kw["bad_fraction"] = d.real(0.05, 0.3)
    kw["legacy_hash_v12"] = d.boolean()
    perturb = d.choice([None, None, None, "value", "length", "offsets", "param"])
    arrays = [k for k, v in kw.items() if isinstance(v, np.ndarray) and k != "offsets"]
    if perturb == "value":
        key = d.choice([k for k in arrays if kw[k].dtype == np.float64])
        kw[key] = kw[key].copy()
        kw[key][d.integer(0, len(kw[key]) - 1)] = d.choice(SPECIAL)
    elif perturb == "length":
        key = d.choice(arrays)
        kw[key] = kw[key][:-1] if d.boolean() else np.append(kw[key], kw[key][:1])
    elif perturb == "offsets":
        off = kw["offsets"].copy()
        choice = d.choice(["start", "end", "order", "empty"])
        if choice == "start":
            off[0] = 1
        elif choice == "end":
            off[-1] += 1
        elif choice == "order" and len(off) > 2:
            off[1] = off[2] + 1
        else:
            off = off[:0]
        kw["offsets"] = off
    elif perturb == "param":
        name, value = d.choice(
            [
                ("n_trials", 0),
                ("n_trials", -1),
                ("grid_spacing", np.nan),
                ("grid_spacing", 0.0),
                ("bad_fraction", np.nan),
                ("cutoff_angle", np.inf),
                ("max_mechanisms", 0),
                ("max_output", -1),
                ("seed", -1),
                ("min_observations", -1),
                ("max_station_distance", np.nan),
            ]
        )
        kw[name] = value
    return perturb, kw


def check_focal_mechanisms(case, outcomes: Counter) -> None:
    """Run one fuzz case: ValueError exactly for invalid input, otherwise
    consistent output. Counts the outcome in ``outcomes``."""
    perturb, kw = case
    must_fail = perturb in ("length", "offsets", "param")
    try:
        out = run(**kw)
    except ValueError:
        outcomes["error"] += 1
        assert must_fail, perturb
        return
    assert not must_fail, perturb
    n_events = len(kw["offsets"]) - 1
    assert len(out["status"]) == n_events
    assert np.all(np.isin(out["status"], [0, 1, 2, 3, 4]))
    assert np.all(np.diff(out["solution_event"]) >= 0)
    ok = out["status"] == 0
    assert np.all(np.bincount(out["solution_event"], minlength=n_events)[ok] >= 1)
    assert np.all(np.isfinite(out["strike"]))
    assert np.all(
        np.bincount(out["acceptable_event"], minlength=n_events) <= kw["max_output"]
    )
    outcomes["solved events"] += int(ok.sum())
    outcomes["events"] += n_events
    outcomes["calls with a solution"] += int(ok.any())
    outcomes["calls"] += 1


FUZZ = settings(
    max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)


@FUZZ
@given(inputs())
def test_fuzz_focal_mechanisms(case):
    check_focal_mechanisms(case, Counter())


@st.composite
def models(draw):
    return build_model(Draws(draw=draw))


def build_model(d: Draws):
    """A valid model and grid, then at most one perturbation."""
    rng = np.random.default_rng(d.integer(0, 2**32 - 1))
    # m and m/s, drawn in km and km/s
    top = d.choice([0.0, -2.0, 1.5]) * 1000.0
    n = d.integer(2, 6)
    depth = top + np.concatenate([[0.0], np.sort(rng.uniform(0.5, 40, n - 1))]) * 1e3
    velocity = np.sort(rng.uniform(3.0, 8.0, n)) * 1000.0
    grid = dict(
        min_depth=top,
        max_depth=top + d.real(8.0, 30.0) * 1000.0,
        depth_spacing=d.real(1.0, 4.0) * 1000.0,
        max_distance=d.real(16.0, 80.0) * 1000.0,
        distance_spacing=d.real(1.0, 8.0) * 1000.0,
        n_rays=d.integer(20, 300),
    )
    perturb = d.choice([None, None, "depth", "velocity", "grid"])
    if perturb == "depth":
        depth[d.integer(0, n - 1)] = d.choice([np.nan, -1e9, 1e9])
    elif perturb == "velocity":
        velocity[d.integer(0, n - 1)] = d.choice([np.nan, 0.0, -1.0])
    elif perturb == "grid":
        key = d.choice(sorted(grid))
        grid[key] = -1 if key == "n_rays" else d.choice([np.nan, -5.0, 0.0])
    return perturb, depth, velocity, grid


def check_takeoff_table(case, seed, outcomes: Counter) -> None:
    """Build one fuzz table and look up angles; ValueError only for an
    invalid model or grid. Counts the outcome in ``outcomes``."""
    perturb, depth, velocity, grid = case
    try:
        table = TakeoffTable(depth, velocity, **grid)
    except ValueError:
        outcomes["table error"] += 1
        assert perturb is not None
        return
    outcomes["tables"] += 1
    rng = np.random.default_rng(seed)
    x = rng.uniform(-5000.0, grid["max_distance"] * 1.5, 20)
    z = rng.uniform(grid["min_depth"] - 2000.0, grid["max_depth"] + 2000.0, 20)
    x[:3] = [np.nan, np.inf, 1e300]
    angle, kind = table.takeoff(x, z)
    assert np.all(np.isnan(angle) == (kind == 0))
    assert np.all(np.isin(kind, [0, 1, 2]))
    inside = (z >= table.depths[0]) & (z <= table.depths[-1]) & (x >= 0)
    inside &= x <= table.distances[-1]
    outcomes["table lookups"] += int(inside.sum())
    outcomes["table angles"] += int((kind[inside] > 0).sum())


@settings(FUZZ, max_examples=100)
@given(models(), st.integers(0, 2**32 - 1))
def test_fuzz_takeoff_table(case, seed):
    check_takeoff_table(case, seed, Counter())


def test_fuzz_inputs_reach_the_success_path():
    """
    Over a fixed sample of fuzz inputs (from a seeded numpy generator, so
    the same in every run, install and test selection) most calls solve
    events and some raise ValueError (``pytest -s`` prints the counts).
    Measured: 96 of 114 calls with a solution (0.84), 177 of 274 events
    solved (0.65), 86 of 200 examples rejected (0.43; ValueError exactly
    for the perturbations that must fail, three of the seven choices).
    """
    outcomes: Counter = Counter()
    rng = np.random.default_rng(SAMPLE_SEED)
    for _ in range(200):
        check_focal_mechanisms(build_inputs(Draws(rng=rng)), outcomes)
    print(dict(outcomes))
    examples = outcomes["calls"] + outcomes["error"]
    assert examples == 200
    assert outcomes["calls with a solution"] >= 0.7 * outcomes["calls"]
    assert outcomes["solved events"] >= 0.5 * outcomes["events"]
    assert 0.25 * examples <= outcomes["error"] <= 0.6 * examples


def test_fuzz_tables_reach_the_success_path():
    """
    Over a fixed sample of fuzz models (seeded as above) most build a table
    and most lookups inside the grid give an angle. Measured: 36 valid
    models of 100 (two of the five perturbation choices are none), 40
    tables built (every valid model and 4 perturbed ones that stay valid),
    271 of 282 lookups inside the grids with an angle (0.96).
    """
    outcomes: Counter = Counter()
    rng = np.random.default_rng(SAMPLE_SEED)
    for _ in range(100):
        case = build_model(Draws(rng=rng))
        outcomes["valid models"] += case[0] is None
        check_takeoff_table(case, int(rng.integers(2**32)), outcomes)
    print(dict(outcomes))
    assert outcomes["tables"] + outcomes["table error"] == 100
    # Every valid model builds (a perturbed one may too), and they are a
    # real share of the sample.
    assert outcomes["tables"] >= outcomes["valid models"] >= 25
    assert outcomes["table angles"] >= 0.8 * outcomes["table lookups"]


SCRIPT = """
import pickle, sys
import numpy as np
from seis._seis import hash as h
from test_hash_bindings import LAYERS, SMALL_GRID, events
ev = events(n_events=12, n_obs=20, seed=3)
out = h.focal_mechanisms(**ev, n_trials=12, seed=9, max_mechanisms=40)
t = h.TakeoffTable(*LAYERS, **SMALL_GRID)
ev.pop("takeoff"); ev.pop("azimuth_sigma"); ev.pop("takeoff_sigma")
ev["distance"] = ev["distance"] * 0.5
tab = h.focal_mechanisms(**ev, tables=[t], depth=np.full(12, 9000.0),
                         depth_sigma=np.full(12, 3000.0), n_trials=8, seed=2)
sys.stdout.buffer.write(pickle.dumps((out, tab, {"angles": t.angles})))
"""


POOL_CODE = {
    # The catalog API with tables: TakeoffTable, the geodesic and the engine.
    "focal_mechanisms": (
        "import warnings\n"
        "warnings.simplefilter('ignore')\n"
        "import seis.source.hash as h\n"
        "h.focal_mechanisms(catalog, stations, model, n_trials=4)\n"
    ),
    "TakeoffTable": (
        "import numpy as np\n"
        "from seis._seis import hash as h\n"
        "t = h.TakeoffTable(np.array([0.0, 30e3]), np.array([5e3, 7e3]),"
        " n_rays=500, max_depth=20e3)\n"
        "t.takeoff(np.linspace(0, 100e3, 1000), np.full(1000, 5e3))\n"
    ),
}


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
@pytest.mark.parametrize("entry", sorted(POOL_CODE))
def test_runs_on_the_seis_pool(entry):
    """The rayon work runs on seis's pool, not rayon's global one."""
    ds = make_synthetic(n_events=3, n_stations=16)
    stations = channel_table(ds.inventory)
    inputs = {"catalog": ds.catalog, "stations": stations, "model": ds.model}
    assert_runs_on_seis_pool(POOL_CODE[entry], given=inputs, threads=3)


def test_thread_count_does_not_change_results():
    # tests/hash, and tests for shared.py
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[here, os.path.dirname(here)])
    # Enough happened to make the comparison meaningful.
    assert len(one[0]["strike"]) >= 12
    assert len(one[1]["acceptable_strike"]) > 0


KERNEL_SCRIPT = """
import hashlib, json, sys
import numpy as np
from seis._seis import hash as h
# tests/hash, and tests for shared.py
sys.path[:0] = [{here!r}, {here!r} + "/.."]
from test_hash_bindings import events
try:
    name = h.kernel()
except ValueError as e:
    name = "ValueError: " + str(e)
ev = events(n_events=6, n_obs=18, seed=5)
n = len(ev["polarity"])
ev["polarity"][::4] = 0
ev["log_sp_ratio"] = np.linspace(-0.5, 1.5, n)
digest = hashlib.sha256()
try:
    for use_sp in (False, True):
        out = h.focal_mechanisms(**ev, n_trials=6, seed=4, use_sp_ratios=use_sp)
        for key in sorted(out):
            digest.update(key.encode() + np.ascontiguousarray(out[key]).tobytes())
    result = digest.hexdigest()
except ValueError as e:
    result = "ValueError: " + str(e)
print(json.dumps([name, result]))
"""


def kernel_run(setting):
    """(kernel name, digest of the results) in a process with
    ``SEIS_HASH_KERNEL`` set to ``setting`` (None: unset)."""
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    env.pop("SEIS_HASH_KERNEL", None)
    if setting is not None:
        env["SEIS_HASH_KERNEL"] = setting
    proc = subprocess.run(
        [sys.executable, "-c", KERNEL_SCRIPT.format(here=here)],
        env=env,
        capture_output=True,
        check=True,
        text=True,
    )
    return tuple(json.loads(proc.stdout))


def test_kernel_override():
    import seis.source.hash

    assert seis.source.hash.kernel() in ("baseline", "avx2")
    baseline = kernel_run("baseline")
    auto = kernel_run(None)
    assert baseline[0] == "baseline"
    assert auto[0] in ("baseline", "avx2")
    assert kernel_run(" Auto ") == auto
    # The two builds give bit-identical results.
    assert len(auto[1]) == 64 and auto[1] == baseline[1]
    avx2 = kernel_run("AVX2")
    if auto[0] == "avx2":
        assert avx2 == auto
    else:
        warnings.warn(
            "no AVX2 and FMA: only the baseline kernels were compared", stacklevel=1
        )
        assert avx2[0].startswith("ValueError: invalid SEIS_HASH_KERNEL: avx2 needs")
        assert avx2[1] == avx2[0]
    # Unknown values are rejected by kernel() and by every computation.
    name, result = kernel_run("sse2")
    expected = (
        "ValueError: invalid SEIS_HASH_KERNEL: "
        '"sse2" is not one of auto, baseline, avx2'
    )
    assert name == result == expected


def test_unknown_keywords_are_errors_even_when_none():
    """A misspelt keyword is a TypeError also with the value None, which
    the known names take as their default."""
    _hash.check_params(n_trials=None)
    with pytest.raises(TypeError, match="unexpected keyword argument 'n_trails'"):
        _hash.check_params(n_trails=None)


def test_takeoff_tables_pickle():
    """A takeoff table pickles (Green River case study: the tables of
    `focal_mechanism_inputs` could not be saved): it is made again from
    its arguments, with the same angles."""
    import pickle

    for table in (TakeoffTable(*LAYERS, **SMALL_GRID), TakeoffTable(*LAYERS)):
        again = pickle.loads(pickle.dumps(table))
        assert again is not table
        np.testing.assert_array_equal(again.angles, table.angles)
        np.testing.assert_array_equal(again.depths, table.depths)
        np.testing.assert_array_equal(again.distances, table.distances)
