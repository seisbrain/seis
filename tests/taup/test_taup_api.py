"""The seis.taup API: catalogs, arrays, tables and grids, model inputs,
model files and their seis.io formats, and warnings."""

from __future__ import annotations

import gzip
import math
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import taup_helpers as th
from seis._seis import taup as _taup
from shared import layers_dataset, node_grid, station_table

import seis.io as sio
from seis import core, taup
from seis.core import velocity
from seis.taup import core as tcore
from seis.warnings import (
    AdjustedWarning,
    DataSkippedWarning,
    EventSkippedWarning,
)

R = 6371000.0
DEG = R * math.pi / 180.0
CRUST = velocity.layered_model(
    [0.0, 20000.0, 35000.0], [5800.0, 6500.0, 8040.0], [3360.0, 3750.0, 4470.0]
)
TVEL = """crust
model
0.0 5.8 3.36 2.7
20.0 5.8 3.36 2.7
20.0 6.5 3.75 2.9
35.0 6.5 3.75 2.9
35.0 8.04 4.47 3.3
6371.0 8.04 4.47 3.3
"""


def no_warnings(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return f(*args, **kwargs)


# ---------------------------------------------------------------- arrays


def test_arrays_units_and_order():
    r = th.travel_times([10000.0, 100000.0], 30 * DEG, phases=["S", "P", "pP"])
    assert r["index"].tolist() == [0, 0, 0, 1, 1, 1]
    assert r["phase"].to_pylist() == ["P", "pP", "S"] * 2
    assert np.all(np.diff(r["time"][:3]) > 0) and np.all(np.diff(r["time"][3:]) > 0)
    # s/m: TauP's 8.84 s/degree of P at 30 degrees
    assert r["ray_parameter"][0] * DEG == pytest.approx(8.8444, abs=1e-3)
    assert r["purist_distance"] == pytest.approx(30 * DEG)
    assert r["purist_name"].to_pylist() == r["phase"].to_pylist()
    assert pd.array(r["phase"], dtype="str").dtype == "str"


def test_arrays_broadcast_and_receiver_depth():
    a = th.travel_times(10000.0, [20 * DEG, 40 * DEG], phases="P")
    b = th.travel_times(
        [10000.0, 10000.0], [20 * DEG, 40 * DEG], receiver_depth=[0.0, 0.0], phases="P"
    )
    np.testing.assert_array_equal(a["time"], b["time"])
    buried = th.travel_times(10000.0, 90 * DEG, receiver_depth=50000.0, phases="P")
    assert buried["time"][0] == pytest.approx(772.34, abs=0.02)  # TauP Java


def test_arrays_errors():
    with pytest.raises(ValueError, match="phase"):
        th.travel_times(0.0, 1.0, phases="Xyz")
    with pytest.raises(ValueError, match="phase names"):
        th.travel_times(0.0, 1.0, phases=[])
    with pytest.raises(ValueError, match="phase names"):
        th.travel_times(0.0, 1.0, phases=[1])
    with pytest.raises(ValueError):
        th.travel_times(-1.0, 1.0, phases="P")
    with pytest.raises(ValueError):
        th.travel_times(0.0, np.nan, phases="P")


def test_skipped_phases_warn_once(synthetic):
    with pytest.warns(DataSkippedWarning, match=r"1 phase\(s\).*Pb") as w:
        df = taup.travel_times(
            synthetic.catalog, synthetic.inventory, phases=["p", "P", "Pb"]
        )
    assert len(w) == 1
    assert len(df) and "Pb" not in set(df["phase"])


def _no_moho():
    """A two-layer planet without a Moho discontinuity near 35 km."""
    profile = pd.DataFrame(
        {
            "depth": [0.0, 3000e3, 3000e3, R],
            "vp": [5000.0, 5000.0, 6000.0, 6000.0],
            "vs": [3000.0, 3000.0, 3500.0, 3500.0],
            "discontinuity": "",
        }
    )
    profile.attrs["name"] = "two"
    return profile


def test_p_prime_p_prime_is_pkppkp():
    a = th.travel_times(0.0, 60 * DEG, phases="P'P'")
    b = th.travel_times(0.0, 60 * DEG, phases="PKPPKP")
    np.testing.assert_array_equal(a["time"], b["time"])
    assert a["phase"].to_pylist() == ["P'P'"] * len(a["time"])


# ---------------------------------------------------------------- models


def test_model_inputs(tmp_path):
    """Names in any case, files, profiles and layered models."""
    d = 25 * DEG

    def p_time(model):
        return th.travel_times(10000.0, d, phases="P", velocity_model=model)["time"][0]

    assert p_time("PREM") == p_time("prem") == p_time(str(_bundled("prem.nd")))
    profile = taup.io.read_nd(_bundled("prem.nd"))
    assert tcore._is_profile(profile) and not tcore._is_profile(CRUST)
    assert p_time(profile) == p_time("prem")
    path = tmp_path / "crust.tvel"
    path.write_text(TVEL)
    assert p_time(path) == pytest.approx(p_time(CRUST), abs=1e-9)
    csv = tmp_path / "crust.csv"
    sio.write_velocity_model(CRUST, csv)
    assert p_time(str(csv)) == p_time(CRUST)
    with pytest.raises(TypeError, match="velocity_model"):
        p_time(42)
    with pytest.raises(ValueError, match="TauP takes spherically"):
        p_time(_grid_path(tmp_path))


def _bundled(name):
    from pathlib import Path

    return Path(__file__).resolve().parents[2] / "crates" / "seis-taup" / "data" / name


def _grid_path(tmp_path):
    from seis.core.proj import Projection

    model = velocity.velocity_grid(
        np.full((2, 2, 2), 5000.0),
        np.full((2, 2, 2), 3000.0),
        x=[0.0, 1000.0],
        y=[0.0, 1000.0],
        depth=[0.0, 1000.0],
        projection=Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"),
    )
    for wave, grid in zip("PS", model, strict=True):
        sio.write_grid(grid, tmp_path / f"m.{wave}.mod", "nonlinloc.grid")
    return tmp_path / "m"


def test_layered_model(monkeypatch):
    built = []

    def build(name, depth, vp, vs, bounds):
        built.append((depth.tolist(), vp.tolist(), vs.tolist(), bounds))
        return real(name, depth, vp, vs, bounds)

    real = tcore._build
    monkeypatch.setattr(tcore, "_build", build)
    shifted = velocity.layered_model(
        [0.0, 18000.0, 35000.0], [5800.0, 6500.0, 8040.0], [3360.0, 3750.0, 4470.0]
    )
    tcore._model(shifted)
    depth, vp, _, bounds = built.pop()
    assert depth == [0.0, 18000.0, 18000.0, 35000.0, 35000.0, R]
    assert vp == [5800.0, 5800.0, 6500.0, 6500.0, 8040.0, 8040.0]
    assert bounds == [None, R, R]  # no Moho named, and no core
    above = velocity.layered_model(
        [-5000.0, -1000.0], [4000.0, 6000.0], [2000.0, 3500.0]
    )
    with pytest.raises(ValueError, match=r"5000 m above sea level.*datum=5000.0"):
        tcore._model(above)
    # what the error says to do: 1 km below sea level is 6 km below the top
    shifted = above.assign(depth=above["depth"] + 5000.0)
    at = {"velocity_model": shifted, "receiver_depth": 5000.0}
    arrays = th.travel_times(6000.0, 20000.0, phases="p", **at)
    table = taup.travel_time_table(
        phases=["P"], distance_max=20000.0, depth_max=6000.0, **at
    )
    node = table[(table["depth"] == 6000.0) & (table["distance"] == 20000.0)]
    assert node["travel_time"].tolist() == pytest.approx(arrays["time"][:1])
    station = pd.DataFrame(
        {
            "network": ["XX"],
            "station": ["A"],
            "latitude": [0.0],
            "longitude": [0.0],
            "elevation": [0.0],
        }
    )
    source = pd.DataFrame(
        {
            "event_id": ["e"],
            "time": [pd.Timestamp("2024-01-01")],
            "latitude": [0.0],
            "longitude": [np.degrees(20000.0 / R)],
            "depth": [1000.0],
        }
    )
    rows = taup.travel_times(
        {"origins": source}, station, shifted, phases="p", datum=5000.0
    )
    assert rows["travel_time"].tolist() == pytest.approx(arrays["time"], abs=1e-6)
    deep = velocity.layered_model([0.0, 7e6], [5000.0, 6000.0], [3000.0, 3500.0])
    with pytest.raises(ValueError, match="centre"):
        tcore._model(deep)
    # a first layer below sea level reaches up to it (as velocity_at)
    low = velocity.layered_model(
        [1000.0, 20000.0, 35000.0], [5800.0, 6500.0, 8040.0], [3360.0, 3750.0, 4470.0]
    )
    a = th.travel_times(10000.0, 50 * DEG / 10, phases="P", velocity_model=low)
    b = th.travel_times(10000.0, 50 * DEG / 10, phases="P", velocity_model=CRUST)
    assert a["time"].tolist() == b["time"].tolist()


def test_layered_models_have_no_core():
    """Discontinuities below the Moho are not a core (found by review: a
    PKP at 300 km and no S from 60 km)."""
    m = velocity.layered_model(
        [0.0, 20000.0, 35000.0, 50000.0],
        [5800.0, 6500.0, 8000.0, 8100.0],
        [3300.0, 3700.0, 4500.0, 4600.0],
    )
    assert tcore._model(m).discontinuities["cmb"] == R
    r = th.travel_times(
        60000.0, [0.0, 1000.0, 300000.0], phases=["ttall"], velocity_model=m
    )
    phases = r["phase"].to_pylist()
    assert not any("K" in p or "c" in p for p in phases)
    for k in range(3):
        mine = [p for p, i in zip(phases, r["index"], strict=True) if i == k]
        assert {"p", "s"} <= set(mine) or {"P", "S"} <= set(mine), mine


def test_profile_checks():
    good = _no_moho()
    assert tcore._is_profile(good) and not tcore._is_profile(CRUST)
    with pytest.raises(ValueError, match=r"needs the columns \['vs'\]"):
        tcore._model(good.drop(columns="vs"))
    with pytest.raises(ValueError, match="real numbers"):
        tcore._model(good.assign(vp=["a", "b", "c", "d"]))
    with pytest.raises(ValueError):
        tcore._model(good.assign(vp=[5000.0, 5000.0, -1.0, 6000.0]))
    with pytest.raises(ValueError, match=r"in m/s .*, got at most .*\(km/s\?\)"):
        tcore._model(good.assign(vp=good["vp"] / 1e3, vs=good["vs"] / 1e3))
    # the binding, not the radius check, refuses depths that are not finite
    with pytest.raises(ValueError, match=r"(?i)depth") as e:
        tcore._model(good.assign(depth=[0.0, np.nan, 3000e3, R]))
    assert "radius" not in str(e.value)
    with pytest.raises(ValueError, match="moho, cmb, iocb or empty, not 'crust'"):
        tcore._model(good.assign(discontinuity=["", "crust", "", ""]))
    with pytest.raises(ValueError, match="moho is at two depths"):
        tcore._model(good.assign(discontinuity=["moho", "moho", "", ""]))
    # a Dataset, as models were
    with pytest.raises(TypeError, match=r"seis\.core\.velocity\.layered_model"):
        tcore._model(layers_dataset(CRUST))


def test_model_cache_evicts_and_reuses():
    """The cache keeps the last used models (LRU), by content."""
    tcore._CACHE.clear()

    def named(k):
        profile = _no_moho()
        profile.attrs["name"] = f"m{k}"
        return profile

    oldest = tcore._model(named(0))
    for k in range(1, tcore._CACHE_SIZE):
        tcore._model(named(k))
    # using the oldest keeps it; the next new model evicts m1 instead
    assert tcore._model(named(0)) is oldest
    tcore._model(named(tcore._CACHE_SIZE))
    assert len(tcore._CACHE) == tcore._CACHE_SIZE
    assert tcore._model(named(0)) is oldest
    second = tcore._model(named(1))
    assert tcore._model(named(1)) is second
    # other velocities are another model
    faster = named(1).assign(vp=named(1).vp * 1.1)
    assert tcore._model(faster) is not second


def test_model_with_named_discontinuities():
    m = tcore._model(_no_moho().assign(discontinuity=["", "moho cmb", "", ""]))
    assert m.discontinuities["moho"] == 3000e3
    assert m.name == "two" and m.radius == R
    # both points of a depth may name it, and an empty cell of a file is NaN
    named = [None, "moho", "moho cmb", np.nan]
    again = tcore._model(_no_moho().assign(discontinuity=named))
    assert again is m


def test_a_profile_is_a_table(tmp_path):
    """It can be changed, and kept as any table."""
    profile = taup.io.read_nd(_bundled("prem.nd"))
    profile.to_csv(tmp_path / "prem.csv", index=False)
    back = pd.read_csv(tmp_path / "prem.csv")
    want = th.travel_times(1e4, 5e6, phases="PcP", velocity_model=profile)
    got = th.travel_times(1e4, 5e6, phases="PcP", velocity_model=back)
    assert got["time"].tolist() == want["time"].tolist() and len(want["time"]) == 1
    # no name at all: an empty column read back is one of NaN
    back = back.assign(discontinuity=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert tcore._model(back).radius == R


# ---------------------------------------------------------------- catalogs


def test_travel_times_of_a_catalog(synthetic):
    df = taup.travel_times(
        synthetic.catalog, synthetic.inventory, CRUST, phases=["p", "P", "s", "S"]
    )
    assert list(df.columns) == [
        "event_id",
        "network",
        "station",
        "distance",
        "phase",
        "time",
        "travel_time",
        "ray_parameter",
        "takeoff_angle",
        "incidence_angle",
        "purist_distance",
        "purist_name",
    ]
    assert df["time"].dtype == "datetime64[ns]" and df["phase"].dtype == "str"
    tables = core.to_tables(synthetic.catalog)
    ref = core.select.reference_origins(tables).set_index("event_id")
    row = df.iloc[0]
    origin = ref.loc[row["event_id"]]
    predicted = origin["time"] + pd.Timedelta(seconds=row["travel_time"])
    assert abs(row["time"] - predicted) <= pd.Timedelta(1, "ns")
    st = station_table(synthetic.inventory).set_index("station").loc[row["station"]]
    dist = core.geo.distance(
        origin["latitude"], origin["longitude"], st["latitude"], st["longitude"]
    )
    assert row["distance"] == pytest.approx(float(dist))
    r = th.travel_times(
        origin["depth"],
        row["distance"],
        phases=["p", "P", "s", "S"],
        velocity_model=CRUST,
    )
    assert row["travel_time"] == r["time"][0]
    n_events, n_stations = len(ref), len(station_table(synthetic.inventory))
    assert (
        set(df.groupby(["event_id", "station"]).size().index)
        == {
            (e, s)
            for e in ref.index
            for s in station_table(synthetic.inventory)["station"]
        }
        and n_events * n_stations > 0
    )


def test_pairs_without_an_arrival(synthetic):
    """The direct waves of a local event go up from it, as p and s: asking for
    P and S finds an arrival of few pairs, which one warning counts."""
    ds = synthetic
    n = len(ds.catalog) * len(station_table(ds.inventory))
    with pytest.warns(DataSkippedWarning) as caught:
        df = taup.travel_times(ds.catalog, ds.inventory, CRUST, phases=["P", "S"])
    without = n - len(df.groupby(["event_id", "station"]))
    assert 0 < without <= n
    (message,) = (str(w.message) for w in caught)
    assert message.startswith(
        f"{without} of {n} event-station pair(s) without an arrival of any phase "
        "asked for (P, S)"
    )
    # the paths and pierce points say the same
    for function in (taup.ray_paths, taup.pierce_points):
        with pytest.warns(DataSkippedWarning) as caught:
            function(ds.catalog, ds.inventory, CRUST, phases=["P", "S"])
        assert [str(w.message) for w in caught] == [message]
    both = ["p", "P", "s", "S"]
    df = no_warnings(taup.travel_times, ds.catalog, ds.inventory, CRUST, phases=both)
    assert len(df.groupby(["event_id", "station"])) == n


def test_travel_times_skips_and_clamps(synthetic):
    small = synthetic.catalog[:3].copy()
    up, none, last = small
    up.origins[0].depth = -500.0
    none.origins, none.preferred_origin_id = [], None
    with (
        pytest.warns(EventSkippedWarning, match="1 event"),
        pytest.warns(AdjustedWarning, match="1 event"),
    ):
        df = taup.travel_times(small, synthetic.inventory, CRUST, phases="ttp")
    assert set(df["event_id"]) == {str(up.resource_id), str(last.resource_id)}


def test_sources_above_the_ground_warn_once(synthetic):
    """One warning for a call, with the number of events, whatever the number of
    stations, their elevations and the phases."""
    high = synthetic.catalog[:3].copy()
    for event in high[:2]:
        event.origins[0].depth = -2500.0
    chans = core.channel_table(synthetic.inventory)
    chans = chans.assign(elevation=100.0 * (chans["station"].rank(method="dense") - 1))
    for function in (taup.travel_times, taup.ray_paths, taup.pierce_points):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            function(high, chans, CRUST, phases=["p", "P", "s", "S"])
        [message] = [str(w.message) for w in caught if w.category is AdjustedWarning]
        assert message.startswith("2 event(s) above the model's top"), message


def test_travel_times_receivers_below_and_above(synthetic):
    """The model hangs at each station's ground by default, or at ``datum``
    (as in seis.greens): a source's model depth is ``depth + datum``, a
    receiver's ``datum - elevation`` (found by review: stations above sea
    level were moved down to it without a word)."""
    chans = core.channel_table(synthetic.inventory)
    first, last = chans["station"].iloc[0], chans["station"].iloc[-1]
    chans = chans.assign(elevation=np.where(chans["station"] == first, -3000.0, 1000.0))
    origin = core.select.reference_origins(core.to_tables(synthetic.catalog[:1])).iloc[
        0
    ]
    for datum, cases in (
        (None, ((first, -3000.0, 0.0), (last, 1000.0, 0.0))),
        (1500.0, ((first, 1500.0, 4500.0), (last, 1500.0, 500.0))),
    ):
        df = taup.travel_times(
            synthetic.catalog[:1], chans, CRUST, phases="ttp", datum=datum
        )
        for st, top, rd in cases:
            row = df[df["station"] == st].iloc[0]
            r = th.travel_times(
                origin["depth"] + top,
                row["distance"],
                receiver_depth=rd,
                phases="ttp",
                velocity_model=CRUST,
            )
            assert row["travel_time"] == r["time"][0]
    with pytest.raises(ValueError, match=r"above the model's top .* higher datum"):
        taup.travel_times(synthetic.catalog[:1], chans, CRUST, phases="P", datum=0.0)
    with pytest.raises(ValueError, match="datum: must be finite"):
        taup.travel_times(synthetic.catalog[:1], chans, CRUST, datum=np.nan)
    # a source above an ocean-bottom station's ground is moved down to it
    with pytest.warns(AdjustedWarning, match="above the model's top") as record:
        taup.travel_times(synthetic.catalog[:1], chans.assign(elevation=-1e5), CRUST)
    assert record[0].filename == __file__  # it points at this call


# ---------------------------------------------------------------- tables


def test_travel_time_table():
    t = taup.travel_time_table(
        CRUST, grid_spacing=5000.0, distance_max=100000.0, depth_max=30000.0
    )
    values = ["travel_time", "ray_parameter", "takeoff_angle", "incidence_angle"]
    assert t.columns.tolist() == ["phase", "depth", "distance", *values]
    # phase by phase and depth by depth over the distances
    nodes = pd.MultiIndex.from_product(
        [["P", "S"], np.arange(7) * 5000.0, np.arange(21) * 5000.0]
    )
    assert pd.MultiIndex.from_frame(t[["phase", "depth", "distance"]]).equals(nodes)
    assert t["phase"].dtype == "str" and t.index.equals(pd.RangeIndex(len(nodes)))
    assert t.attrs == {"model": "seis", "spacing": 5000.0, "receiver_depth": 0.0}
    # the first of the P phases at one node, from the arrays
    r = th.travel_times(10000.0, 50000.0, phases="ttp", velocity_model=CRUST)
    k = np.argmin(r["time"])
    [node] = t.query("phase == 'P' and distance == 50000 and depth == 10000").to_dict(
        "records"
    )
    for name in values:
        assert node[name] == r[name.removeprefix("travel_")][k], name
    assert node_grid(t, "P").loc[0.0, 0.0] == 0.0


def _first_by_chords(tops, speeds, depth, x):
    """The first arrivals (s) at the distances ``x`` (m) of a source at ``depth``
    (m) in layers of constant velocity, where a ray is a straight chord."""
    edges = R - np.sort([*tops, depth, R])  # the layers, that of the source in two
    v = np.array(speeds)[np.searchsorted(tops, R - edges[:-1], side="right") - 1]
    above = int((edges[1:] >= R - depth).sum())
    first = np.full(len(x), np.inf)
    s = np.linspace(1e-6, 1 - 1e-6, 4000)
    for turn in range(above - 1, len(v)):  # the direct ray, then one from each layer
        n = turn + 1
        upper, lower = edges[:n], edges[1 : n + 1].copy()
        if turn >= above:
            lower[-1] = upper[-1]
        most = (lower / v[:n]).min()
        least = 0.0 if turn < above else edges[n] / v[turn]
        # the ray parameters, closer where a ray grazes an interface
        p = most - max(most - least, 0.0) * s**2
        chord = p[:, None] * v[:n]  # its distance from the centre
        end = np.maximum(edges[1 : n + 1], chord)  # of the layer, or where it turns
        legs = np.where(np.arange(n) < above, 1, 2)
        angle = legs * (np.arccos(chord / upper) - np.arccos(chord / end))
        length = np.sqrt(upper**2 - chord**2) - np.sqrt(end**2 - chord**2)
        far, time = R * angle.sum(axis=1), (legs * length / v[:n]).sum(axis=1)
        there = (far[:-1] - x[:, None]) * (far[1:] - x[:, None]) <= 0
        time = time[:-1] + p[:-1] / R * (x[:, None] - far[:-1])
        first = np.minimum(first, np.where(there, time, np.inf).min(axis=1))
    return first


def test_a_slower_layer_below_the_source():
    """A ray that turns above a slower layer does not go through it: the first
    arrivals of sources just above are those of straight chords."""
    tops = [0.0, 5000.0, 12000.0, 20000.0, 35000.0]
    vp = [5000.0, 6200.0, 5500.0, 6600.0, 8000.0]
    vs = [2900.0, 3600.0, 3150.0, 3800.0, 4600.0]
    table = taup.travel_time_table(
        velocity.layered_model(tops, vp, vs),
        grid_spacing=750.0,
        distance_max=165000.0,
        depth_max=6750.0,
    )
    for phase, speeds in (("P", vp), ("S", vs)):
        times = node_grid(table, phase).iloc[1:]
        for depth in (5250.0, 6000.0, 6750.0):
            want = _first_by_chords(tops, speeds, depth, times.index.to_numpy())
            np.testing.assert_allclose(times[depth], want, rtol=0, atol=2e-3)


def test_travel_time_table_options(synthetic):
    both = taup.travel_time_table(CRUST, distance_max=5000.0, depth_max=5000.0)
    for phase in ("P", "S"):
        one = taup.travel_time_table(
            CRUST, phases=[phase], distance_max=5000.0, depth_max=5000.0
        )
        want = both[both["phase"] == phase].reset_index(drop=True)
        pd.testing.assert_frame_equal(one, want)
    # a string is one name
    one = taup.travel_time_table(
        CRUST, phases="S", distance_max=5000.0, depth_max=5000.0
    )
    assert set(one["phase"]) == {"S"}
    for bad in ([], ["Pn"], ["P", "PcP"], "PP", "PS", "", {"P": ["Pg"]}):
        with pytest.raises(ValueError, match="phases: must be 'P', 'S' or both"):
            taup.travel_time_table(phases=bad)
        with pytest.raises(ValueError, match="phases: must be 'P', 'S' or both"):
            taup.travel_time_grids(synthetic.inventory, phases=bad)
    with pytest.raises(ValueError, match="grid_spacing"):
        taup.travel_time_table(grid_spacing=0.0)
    with pytest.raises(ValueError, match="depth_max"):
        taup.travel_time_table(depth_max=np.inf)


def test_grids(synthetic):
    grids = taup.travel_time_grids(
        synthetic.inventory,
        CRUST,
        grid_spacing=2000.0,
        distance_max=150000.0,
        depth_max=30000.0,
    )
    assert {g.attrs["phase"] for g in grids} == {"P", "S"}
    a, b = grids.select(phase="P")[:2]
    g = a
    assert g.attrs["grid_type"] == "TIME2D" and g.attrs["phase"] == "P"
    assert g.dims == ("distance", "depth")
    core.grid.check_grid(g)
    t = taup.travel_time_table(
        CRUST, grid_spacing=2000.0, distance_max=150000.0, depth_max=30000.0
    )
    np.testing.assert_array_equal(g.data, node_grid(t, "P"))
    # stations at one depth share the read-only values
    assert np.shares_memory(a.data, b.data) and not a.data.flags.writeable


def test_grids_locate_with_nonlinloc(synthetic):
    import seis.locate.nonlinloc as nll

    grids = taup.travel_time_grids(
        synthetic.inventory, synthetic.model, grid_spacing=1000.0, depth_max=30000.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = nll.locate(synthetic.catalog, synthetic.inventory, grids=grids)
    loc = core.select.reference_origins(core.to_tables(out))
    start = core.select.reference_origins(core.to_tables(synthetic.catalog))
    # every event got a new preferred origin, close to the truth (the
    # starting origins are 1 to 3 km off)
    assert len(loc) == len(synthetic.truth) == 6
    assert (loc["resource_id"].to_numpy() != start["resource_id"].to_numpy()).all()
    m = loc.merge(synthetic.truth, on="event_id", suffixes=("", "_true"))
    off = core.geo.distance(
        m.latitude.to_numpy(),
        m.longitude.to_numpy(),
        m.latitude_true.to_numpy(),
        m.longitude_true.to_numpy(),
    )
    assert off.max() < 100.0
    assert np.abs(m.depth - m.depth_true).max() < 200.0


def test_grids_errors(synthetic):
    with pytest.raises(ValueError, match="no stations"):
        taup.travel_time_grids(core.channel_table(synthetic.inventory).iloc[:0])
    with pytest.raises(ValueError, match="no stations"):
        taup.travel_times(
            synthetic.catalog, core.channel_table(synthetic.inventory).iloc[:0]
        )


def test_grids_keep_station_elevations(synthetic):
    """Grids hang the model at each station's ground, or at ``datum``: the
    depth axis (below sea level) starts at the model's top and the source
    attr is the receiver's depth below sea level, as NonLinLoc's (found by
    review: a station at 2000 m was moved down to sea level, 0.4 s early,
    and events above sea level were off its grid)."""
    chans = core.channel_table(synthetic.inventory)
    high = chans["station"].iloc[0]
    chans = chans.assign(elevation=np.where(chans["station"] == high, 2000.0, 0.0))
    kw = {"grid_spacing": 1000.0, "distance_max": 30000.0, "depth_max": 10000.0}

    def pick(grids, station):
        return grids.select(station=f"*_{station}_*", phase="P")[0]

    def at(grid, **node):
        [value] = grid.select(**{k: (v, v) for k, v in node.items()}).data.ravel()
        return value

    grids = taup.travel_time_grids(chans, CRUST, **kw)
    up, low = pick(grids, high), pick(grids, chans["station"].iloc[-1])
    depth = up.get_array("depth")
    assert depth[0] == -2000.0 and depth[-1] >= 10000.0
    assert up.attrs["source"][2] == -2000.0
    depth = low.get_array("depth")
    assert math.copysign(1.0, depth[0]) == 1.0 == depth[1] / 1e3
    table = taup.travel_time_table(CRUST, **{**kw, "depth_max": 12000.0})
    want = node_grid(table, "P").loc[10000.0, 7000.0]
    assert at(up, distance=10000.0, depth=5000.0) == want
    # a common datum: every grid from -datum, the receivers buried below it
    grids = taup.travel_time_grids(chans, CRUST, datum=2500.0, **kw)
    up, low = pick(grids, high), pick(grids, chans["station"].iloc[-1])
    assert [g.get_coord("depth").min() for g in (up, low)] == [-2500.0] * 2
    assert (up.attrs["source"][2], low.attrs["source"][2]) == (-2000.0, 0.0)
    table = taup.travel_time_table(
        CRUST, **{**kw, "depth_max": 13000.0}, receiver_depth=500.0
    )
    want = node_grid(table, "P").loc[10000.0, 7000.0]
    assert at(up, distance=10000.0, depth=4500.0) == want
    with pytest.raises(ValueError, match="higher datum"):
        taup.travel_time_grids(chans, CRUST, datum=1000.0, **kw)
    # only each label's first channel is placed: a later one above the datum
    # is not an error
    split = chans.assign(
        elevation=np.where(
            (chans["station"] == high) & (chans.index > chans.index[0]), 2000.0, 0.0
        )
    )
    with pytest.warns(AdjustedWarning):
        grids = taup.travel_time_grids(split, CRUST, datum=1000.0, **kw)
    assert pick(grids, high).attrs["source"][2] == 0.0
    # ocean-bottom stations: the grids start at the sea floor, which must be
    # above depth_max at every station
    deep = chans.assign(elevation=-3000.0)
    mixed = chans.assign(elevation=np.where(chans["station"] == high, -3000.0, 0.0))
    for stations in (deep, mixed):
        with pytest.raises(ValueError, match=r"depth_max .* is above the model's top"):
            taup.travel_time_grids(stations, CRUST, **{**kw, "depth_max": 2000.0})
    grids = taup.travel_time_grids(deep, CRUST, **kw)
    assert grids[0].get_coord("depth").min() == 3000.0


def test_phase_names_must_end_at_the_receiver():
    """A name ending at a reflector is refused, not taken for a ray that
    stops there (found by review: ``Pv410`` won P's first arrival by 6.9 s
    with a NaN incidence angle)."""
    with pytest.raises(ValueError, match="Pv410 ends in v410"):
        th.travel_times(0.0, 10 * DEG, phases=["P", "Pv410"])
    for name in ("Pv410", "PKi", "PKKdiff", "PP^410", ""):
        with pytest.raises(ValueError, match="invalid phase name"):
            th.travel_times(0.0, 10 * DEG, phases=[name])


def test_small_planets_and_the_antipode(tmp_path, synthetic):
    """A crustal .nd read as a TauP profile is refused (found by review: a
    planet of 60 km, P at 300 km in 12 s), and so is a table past the
    antipode."""
    crust = tmp_path / "crust.nd"
    crust.write_text("0 5.8 3.3\n20 5.8 3.3\n20 6.5 3.75\n35 6.5 3.75\n60 8 4.5\n")
    with pytest.raises(ValueError, match=r"radius 60000 m.*read_velocity_model"):
        taup.travel_time_table(crust)
    layered = sio.read_velocity_model(crust, gradient_step=1000.0)
    t = taup.travel_time_table(layered, distance_max=300000.0, depth_max=10000.0)
    assert node_grid(t, "P").loc[300000.0, 0.0] > 40.0
    profile = taup.io.read_nd(crust)
    profile.attrs["radius"] = 1.0
    with pytest.raises(ValueError, match="radius attr"):
        th.travel_times(0.0, 1000.0, phases="P", velocity_model=profile)
    profile.attrs["radius"] = 60000.0
    small = th.travel_times(0.0, 1000.0, phases="P", velocity_model=profile)
    assert len(small["time"]) and np.isfinite(small["time"]).all()
    with pytest.raises(ValueError, match="past the antipode"):
        taup.travel_time_table(distance_max=math.pi * R + 1.0)
    # (the last node, the first at or beyond distance_max, counts)
    with pytest.raises(ValueError, match=r"reaches 2\.1e\+07 m"):
        taup.travel_time_table(distance_max=2.0e7, grid_spacing=3.0e6)
    with pytest.raises(ValueError, match="past the antipode"):
        taup.travel_time_grids(
            synthetic.inventory, distance_max=2.1e7, depth_max=1000.0
        )


def test_unknown_model_names():
    """An unknown model name is a ValueError naming the bundled models, not
    a FileNotFoundError (found by review)."""
    from seis.taup.compat import TauPyModel

    for name in ("iasp92", "ak135f", "jb"):
        with pytest.raises(ValueError, match=r"unknown model .*ak135, iasp91, prem"):
            th.travel_times(0.0, 1000.0, phases="P", velocity_model=name)
        with pytest.raises(ValueError, match="obspy/taup/data"):
            TauPyModel(name)
    with pytest.raises(FileNotFoundError):
        th.travel_times(0.0, 1000.0, phases="P", velocity_model="models/iasp92")


# ---------------------------------------------------------------- files


def test_read_nd_and_tvel(tmp_path):
    p = taup.io.read_nd(_bundled("prem.nd"))
    assert p.attrs == {"name": "prem"}
    columns = ["depth", "vp", "vs", "density", "qp", "qs", "discontinuity"]
    assert list(p.columns) == columns and p.density[0] == 2600.0
    named = p[p.discontinuity != ""]
    assert named.discontinuity.tolist() == ["moho", "cmb", "iocb"]
    assert named.depth.tolist() == [24400.0, 2891000.0, 5149500.0]
    # on the first point of each depth, with the velocities above it
    assert (p.depth.shift(-1)[named.index] == named.depth).all()
    t = taup.io.read_tvel(text=TVEL)
    assert t.attrs == {"name": "seis"} and t.depth.iloc[-1] == R
    assert t.discontinuity.tolist() == [""] * len(t)
    gz = tmp_path / "ak135.tvel.gz"
    gz.write_bytes(gzip.compress(_bundled("ak135.tvel").read_bytes()))
    assert taup.io.read_tvel(gz).attrs["name"] == "ak135"
    with pytest.raises(ValueError):
        taup.io.read_tvel(text="x\ny\n0 a b\n")
    with pytest.raises(ValueError):
        taup.io.read_nd(path=_bundled("prem.nd"), text=TVEL)


def test_a_model_in_metres_is_refused(tmp_path):
    """A .tvel written in m (read as km: a planet of 6.4 million km) needs
    millions of slowness layers: an error, not a hang."""
    path = tmp_path / "metres.tvel"
    path.write_text("m\nm\n0 5800 3400\n6371000 5800 3400\n")
    with pytest.raises(ValueError, match=r"slowness layers.*units, m and m/s \(km"):
        th.travel_times(0.0, 1000.0, phases="P", velocity_model=path)


def test_seis_io_formats(tmp_path):
    path = tmp_path / "crust.tvel"
    path.write_text(TVEL)
    m = sio.read_velocity_model(path)
    assert (
        m.depth.values.tolist() == [0.0, 20000.0, 35000.0]
        and m.attrs["name"] == "crust"
    )
    graded = tmp_path / "graded.nd"
    graded.write_text("0 5 3\n10 6 3.5\nmantle\n10 8 4.5\n20 8 4.5\n")
    with pytest.raises(ValueError, match="gradient_step"):
        sio.read_velocity_model(graded)
    m = sio.read_velocity_model(graded, gradient_step=5000.0)
    assert m.vp.values.tolist() == [5250.0, 5750.0, 8000.0]
    with pytest.raises(ValueError, match="fluid"):
        sio.read_velocity_model(_bundled("prem.nd"), gradient_step=1000.0)
    with pytest.raises(ValueError, match="not a TauP model"):
        sio.read_velocity_model(text="1 2\n", file_format="taup.nd")
    assert (
        sio.read_velocity_model(text=TVEL, file_format="taup.tvel").attrs["name"]
        == "seis"
    )


# ---------------------------------------------------------------- review


def test_huge_distances_wrap():
    """A huge finite distance is its remainder of a lap (ObsPy's loop never
    ends for 1e30 m)."""
    degrees = 1e30 / R * (180.0 / math.pi) % 360.0
    a = th.travel_times(10000.0, 1e30, phases="P")
    b = th.travel_times(10000.0, degrees * DEG, phases="P")
    assert len(a["time"]) == 1
    assert a["time"] == pytest.approx(b["time"], rel=1e-9)


def test_tables_of_a_deeper_receiver():
    """Sources above the receiver find the ray straight down to it (found by
    review: P 994 s, PKiKP, and no S from the surface to 1 km below)."""
    table = taup.travel_time_table(
        distance_max=3000.0, depth_max=3000.0, receiver_depth=1000.0
    )
    assert np.isfinite(table["travel_time"]).all()
    assert node_grid(table, "P").loc[0.0, 0.0] == pytest.approx(1.0 / 5.8, rel=1e-6)
    up = taup.travel_time_table(distance_max=3000.0, depth_max=3000.0)
    down, up = table.query("depth == 0"), up.query("depth == 1000")
    assert len(down) == len(up) == 8
    for name in ("travel_time", "ray_parameter"):
        assert down[name].to_numpy() == pytest.approx(up[name].to_numpy(), rel=1e-9)
    assert down["takeoff_angle"].to_numpy() == pytest.approx(
        up["incidence_angle"].to_numpy(), abs=1e-9
    )


def test_tables_warn_skipped_phases_once(synthetic, monkeypatch):
    """A phase that the model cannot have, once for P and S and all depths."""
    groups = {"P": ["0kmps", "p", "P"], "S": ["0kmps", "s", "S"]}
    monkeypatch.setattr(tcore, "_FIRST", groups)
    small = {"distance_max": 2000.0, "depth_max": 2000.0}
    with pytest.warns(DataSkippedWarning, match="0kmps") as record:
        table = taup.travel_time_table(**small)
    assert len([w for w in record if w.category is DataSkippedWarning]) == 1
    assert np.isfinite(table["travel_time"]).all()
    with pytest.warns(DataSkippedWarning) as record:
        taup.travel_time_grids(synthetic.inventory, **small)
    assert len([w for w in record if w.category is DataSkippedWarning]) == 1


def test_sizes_are_checked_before_arrays_are_made(synthetic, monkeypatch):
    with pytest.raises(ValueError, match="times grid_spacing"):
        taup.travel_time_table(grid_spacing=1e-310)
    with pytest.raises(ValueError, match="times grid_spacing"):
        taup.travel_time_table(grid_spacing=1e-3)
    with pytest.raises(ValueError, match="nodes; use a larger grid_spacing"):
        taup.travel_time_table(grid_spacing=50.0, distance_max=1e6, depth_max=1e6)
    with pytest.raises(ValueError, match="times grid_spacing"):
        taup.travel_time_grids(synthetic.inventory, grid_spacing=1e-310)
    monkeypatch.setattr(tcore, "_MAX_QUERIES", 10)
    with pytest.raises(ValueError, match="split the catalog"):
        taup.travel_times(synthetic.catalog, synthetic.inventory, phases="P")


def test_model_inputs_review(tmp_path):
    # a compressed TauP file is read as one (ak135 has a fluid core)
    gz = tmp_path / "ak135.tvel.gz"
    gz.write_bytes(gzip.compress(_bundled("ak135.tvel").read_bytes()))
    a = th.travel_times(10000.0, 150 * DEG, phases="PKP", velocity_model=gz)
    b = th.travel_times(10000.0, 150 * DEG, phases="PKP", velocity_model="ak135")
    assert a["time"].tolist() == b["time"].tolist() and len(a["time"])
    # a 3D model is a ValueError, as its file is
    grid = velocity.layered_to_grid(
        CRUST,
        x=[0.0, 1000.0],
        y=[0.0, 1000.0],
        depth=[0.0, 1000.0],
        projection="AZIMUTHAL_EQUIDIST WGS-84 40 -120 0",
    )
    with pytest.raises(ValueError, match="1D velocity models only"):
        th.travel_times(0.0, 1000.0, phases="P", velocity_model=grid)


def test_errors_name_the_first_bad_query_in_metres():
    z = np.full(64, 10000.0)
    z[3], z[40] = -1.0, 7e6
    for _ in range(10):
        with pytest.raises(ValueError, match=r"source_depth\[3\]: .* m\), got -1$"):
            th.travel_times(z, 1000.0, phases="P")


def test_slow_surface_waves_are_skipped():
    slow = "0." + "0" * 305 + "1kmps"
    r = th.travel_times(0.0, 1000.0, phases=[slow, "4kmps"])
    assert "too small" in r["skipped"][0][1]
    assert np.isfinite(r["time"]).all() and set(r["phase"].to_pylist()) == {"4kmps"}


def test_catalog_times_past_2262_are_errors(synthetic):
    from obspy import UTCDateTime

    catalog = synthetic.catalog[:1].copy()
    catalog[0].preferred_origin().time = UTCDateTime(2262, 4, 11, 23, 47, 16)
    with pytest.raises(ValueError, match="2262"):
        taup.travel_times(catalog, synthetic.inventory, phases=["s", "S"])


def test_results_are_read_only():
    p = taup.io.read_nd(_bundled("prem.nd"))
    assert not p.vp.values.flags.writeable and not p.depth.values.flags.writeable
    t = taup.travel_time_table(distance_max=2000.0, depth_max=2000.0)
    for name in t.columns.drop("phase"):
        assert not t[name].values.flags.writeable


def test_limits():
    assert _taup.LIMITS["max_queries"] == 2**26
    assert _taup.LIMITS["max_slowness_layers"] == 10_000


def test_import_seis_reaches_taup():
    import subprocess
    import sys

    code = "import seis\nprint(seis.taup.travel_times.__name__, 'taup' in dir(seis))"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["travel_times", "True"]


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    from seis.test import assert_runs_on_seis_pool

    assert_runs_on_seis_pool(
        "from seis import taup\n"
        "from seis.taup.compat import TauPyModel\n"
        "TauPyModel('iasp91').get_travel_times(10.0, 30.0)\n"
        "taup.travel_time_table(distance_max=3000.0, depth_max=3000.0)\n"
    )
