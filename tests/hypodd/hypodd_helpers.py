"""Shared data of the HypoDD tests (cached; the test modules wrap them in
fixtures)."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import numpy as np
import pandas as pd
from obspy.core.event import Arrival, Origin
from seis._seis import hypodd as _hypodd
from shared import make_synthetic

from seis.core import to_catalog, to_tables
from seis.core._relative import station_codes
from seis.core.velocity import old_form
from seis.locate.hypodd import io
from seis.locate.hypodd._catalog import (
    catalog_picks,
    collect,
    schedule_array,
    schedule_frame,
)

#: ph2dt parameters for the small synthetic catalogs.
PH = dict(min_obs=4, settings={"maxdist": 200000.0})

#: hypoDD parameters for the small synthetic catalogs.
SMALL = dict(min_obs=4, max_station_distance=200000.0)


def sets(*rows) -> pd.DataFrame:
    """The ``schedule`` of lines of hypoDD.inp (cutoffs of -9 for none, and
    distances in m)."""
    a = np.array(rows, dtype=np.float64)
    cutoffs = a[:, [3, 4, 7, 8]]
    a[:, [3, 4, 7, 8]] = np.where(cutoffs == -9, np.inf, cutoffs)
    return schedule_frame(a)


def table(out) -> pd.DataFrame:
    """The preferred origins of a result, one row per event in its order, with
    whether HypoDD made it (``relocated``), the ``comment`` of the origin or,
    for others, of the event, and the numbers of times by kind in the comment."""
    out = to_tables(out)
    origins = out.origins[out.origins["preferred"].to_numpy(dtype=bool)]
    events = out.events[["event_id", "comments"]]
    frame = events.merge(origins, how="left", on="event_id", suffixes=("_event", ""))
    frame["relocated"] = frame["method_id"].fillna("").str.endswith("/hypodd")
    source = frame["comments"].where(frame["relocated"], frame["comments_event"])
    frame["comment"] = source.str[-1].fillna("")
    counts = frame["comment"].str.extract(
        r"(\d+) P and (\d+) S cross-correlation, (\d+) P and (\d+) S catalog"
    )
    frame[["n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s"]] = counts.astype(float)
    return frame


#: What two runs on the same input have in common (ids are new in each).
SAME = [
    *("event_id", "time", "latitude", "longitude", "depth", "relocated", "comment"),
    *("max_horizontal_uncertainty", "min_horizontal_uncertainty"),
    *("depth_uncertainty", "time_uncertainty", "cluster", "cluster_size"),
    *("n_dt_p", "n_dt_s"),
]


def assert_same(a, b) -> None:
    """Two results (or their `table()`) are the same."""
    a, b = (x if isinstance(x, pd.DataFrame) else table(x) for x in (a, b))
    pd.testing.assert_frame_equal(a[SAME], b[SAME])


def layers(model) -> tuple[np.ndarray, ...]:
    """The binding's arrays of a model whose top is at 0."""
    model = old_form(model)
    return tuple(model[k].to_numpy(np.float64) for k in ("depth", "vp", "vs"))


def pick_times(events, stations, picks, **kw) -> dict:
    """The binding's differential times of picks, without their rows."""
    dt = _hypodd.ph2dt(events, stations, picks, **kw)
    return {k: v for k, v in dt.items() if k not in ("pick_1", "pick_2")}


def relative(catalog, truth):
    """Horizontal (m) and vertical (m) errors of the preferred origins
    relative to the truth, with the mean error removed (double-difference
    locations are relative)."""
    lat0 = np.radians(truth["latitude"].mean())
    rows = []
    for event, (_, t) in zip(catalog, truth.iterrows(), strict=True):
        o = event.preferred_origin()
        rows.append(
            (
                (o.longitude - t.longitude) * 111195.0 * np.cos(lat0),
                (o.latitude - t.latitude) * 111195.0,
                o.depth - t.depth,
            )
        )
    d = np.array(rows)
    assert np.isfinite(d).all()
    d -= d.mean(axis=0)
    return np.hypot(d[:, 0], d[:, 1]), d[:, 2]


@cache
def exact_dataset():
    """Twelve events with exact picks."""
    return make_synthetic(n_events=12, seed=3)


@cache
def noisy_dataset():
    """Twelve events with 10 ms pick noise."""
    return make_synthetic(n_events=12, pick_noise=0.01, seed=3)


@cache
def synthetic_arrays():
    """Event, station and pick columns of :func:`exact_dataset`, and the
    picks' rows."""
    dataset = exact_dataset()
    inputs = collect(to_tables(dataset.catalog), dataset.inventory)
    picks, rows = catalog_picks(inputs)
    return inputs, picks, rows


#: Arrival weights of :func:`with_arrivals`, by pick: ph2dt's flag of a
#: pick to use always (negative, one so small that four decimals would
#: print it as -0.0000) among ordinary weights.
ARRIVAL_WEIGHTS = (1.0, 0.5, 0.25, 0.8, -0.3, 1.0, 0.6, -0.00001)


def codes_of(inputs) -> list[str]:
    """The station codes of HypoDD's files for the stations of ``inputs``."""
    codes = station_codes(inputs.station_keys, 7)
    return [codes[k] for k in inputs.station_keys]


def with_arrivals(dataset):
    """
    ``dataset`` with arrivals on the reference (preferred) origin of each
    event: one per pick, weighted by :data:`ARRIVAL_WEIGHTS` in turn
    (shifted by one per event, so that the two picks of a pair differ), and
    every third pick also named by an earlier arrival of another weight
    and phase (the last arrival of a pick counts). Every seventh pick has
    no phase hint, so its phase is that of its last arrival. A second,
    later origin (not preferred) has arrivals of weight 0 for every pick,
    which must not be read.
    """
    catalog = to_catalog(dataset.catalog)
    k = 0
    for e, event in enumerate(catalog):
        origin = event.preferred_origin()
        decoy = Origin(
            time=origin.time, latitude=origin.latitude, longitude=origin.longitude
        )
        decoy.depth = origin.depth
        for pick in event.picks:
            phase = pick.phase_hint
            if k % 3 == 0:
                origin.arrivals.append(
                    Arrival(
                        pick_id=pick.resource_id,
                        phase="S" if phase == "P" else "P",
                        time_weight=0.05,
                    )
                )
            if k % 7 == 0:
                pick.phase_hint = None
            origin.arrivals.append(
                Arrival(
                    pick_id=pick.resource_id,
                    phase=phase,
                    time_weight=ARRIVAL_WEIGHTS[(k + e) % len(ARRIVAL_WEIGHTS)],
                )
            )
            decoy.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=0.0))
            k += 1
        event.origins.append(decoy)
    return replace(dataset, catalog=catalog)


#: Origin time corrections (s) of the dt.cc pairs of :func:`write_hypodd_files`,
#: in turn: known (0 and not) and unknown (NaN, written as -999).
OTC = (0.0, 0.02, np.nan, -0.01)


def write_hypodd_files(
    directory, *, data: str = "both", top_shift: float = 0.0, **params
) -> None:
    """
    hypoDD input files of :func:`exact_dataset` in ``directory``: station.dat,
    event.dat, dt.ct (ph2dt's, of :data:`PH`), dt.cc (the same pairs and
    stations with ``dt`` = TT1 - TT2 + OTC, OTC from :data:`OTC` by pair,
    and weight 0.8) and hypoDD.inp with ``data`` and ``params``, its layer
    tops moved by ``top_shift`` m (the events and stations stay).
    """
    inputs, picks, _ = synthetic_arrays()
    layers = exact_dataset().model.to_frame()
    ids, codes = inputs.events["id"], np.asarray(codes_of(inputs), dtype=object)
    stations = pd.DataFrame({"code": codes, **inputs.stations})
    columns = ("id", "time", "latitude", "longitude", "depth")
    events = pd.DataFrame({k: inputs.events[k] for k in columns})
    dt = pick_times(inputs.events, inputs.stations, picks, min_obs=4, maxdist=2e5)
    ct = pd.DataFrame(
        {
            "id_1": ids[dt["event_1"]],
            "id_2": ids[dt["event_2"]],
            "station": codes[dt["station"]],
            "travel_time_1": dt["travel_time_1"],
            "travel_time_2": dt["travel_time_2"],
            "weight": dt["weight"],
            "phase": np.where(dt["phase"] == 1, "S", "P"),
        }
    )
    pair = ct.groupby(["id_1", "id_2"], sort=False).ngroup().to_numpy()
    otc = np.asarray(OTC)[pair % len(OTC)]
    cc = ct[["id_1", "id_2", "station", "phase"]].assign(
        dt=ct["travel_time_1"] - ct["travel_time_2"] + np.nan_to_num(otc),
        weight=0.8,
        origin_time_correction=otc,
    )
    io.write_stations(stations, directory / "station.dat")
    io.write_events(events, directory / "event.dat")
    io.write_dt_ct(ct, directory / "dt.ct")
    io.write_dt_cc(cc, directory / "dt.cc")
    files = {
        "dt_ct": "dt.ct",
        "dt_cc": "dt.cc",
        "events": "event.dat",
        "stations": "station.dat",
        "loc": "hypoDD.loc",
        "reloc": "hypoDD.reloc",
    }
    io.write_hypodd_inp(
        files,
        layers.assign(depth_min=layers["depth_min"] + top_shift),
        directory / "hypoDD.inp",
        data=data,
        **params,
    )


def file_arrays(directory) -> dict:
    """The input files of :func:`write_hypodd_files` as the arguments of the
    binding, by the readers alone."""
    inp = io.read_hypodd_inp(directory / "hypoDD.inp")
    stations = io.read_stations(directory / "station.dat")
    events = io.read_events(directory / "event.dat")
    row = pd.Series(np.arange(len(events)), index=events["id"])
    srow = pd.Series(np.arange(len(stations)), index=stations["code"])

    def rows(dt):
        return {
            "event_1": row[dt["id_1"]].to_numpy(np.int64),
            "event_2": row[dt["id_2"]].to_numpy(np.int64),
            "station": srow[dt["station"]].to_numpy(np.int64),
            "weight": dt["weight"].to_numpy(np.float64),
            "phase": (dt["phase"] == "S").to_numpy(np.int64),
        }

    ct = io.read_dt_ct(directory / "dt.ct", events=events, stations=stations)
    cc = io.read_dt_cc(directory / "dt.cc", events=events, stations=stations)
    columns = ("id", "time", "latitude", "longitude", "depth")
    return dict(
        events={k: events[k].to_numpy() for k in columns},
        stations={
            k: stations[k].to_numpy() for k in ("latitude", "longitude", "elevation")
        },
        **{
            f"model_{k}": inp["velocity_model"][column].to_numpy(np.float64)
            for k, column in (("top", "depth"), ("vp", "vp"), ("vs", "vs"))
        },
        catalog_dt={
            **rows(ct),
            "travel_time_1": ct["travel_time_1"].to_numpy(),
            "travel_time_2": ct["travel_time_2"].to_numpy(),
        },
        cross_dt={
            **rows(cc),
            "dt": cc["dt"].to_numpy(),
            "origin_time_correction": cc["origin_time_correction"].to_numpy(),
        },
        schedule=schedule_array(inp["schedule"]),
        **{k: v for k, v in (inp | inp["settings"]).items() if k in _hypodd.DEFAULTS},
    )


def relocate_in_file_frame(directory, kinds=("cc", "ct")) -> dict:
    """The crate run (the binding's ``events`` table) on the raw contents of
    the files of :func:`write_hypodd_files` in ``directory``, layer tops as
    in hypoDD.inp, with the data ``kinds`` given: the frame of the Rust
    oracle tests and of the original program."""
    arrays = file_arrays(directory)
    for kind, key in (("cc", "cross_dt"), ("ct", "catalog_dt")):
        if kind not in kinds:
            del arrays[key]
    return _hypodd.relocate(**arrays)["events"]
