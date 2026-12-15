"""Shared data of the HypoDD tests (cached; the test modules wrap them in
fixtures)."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import numpy as np
import pytest
from conftest import env_flag
from obspy.core.event import Arrival, Origin

from aseis.hypodd._catalog import catalog_picks, collect
from aseis.testing import make_synthetic_dataset

#: Marks tests that take minutes; they run with ``ASEIS_SLOW_TESTS=1``.
slow = pytest.mark.skipif(
    not env_flag("ASEIS_SLOW_TESTS"),
    reason="slow test (set ASEIS_SLOW_TESTS=1)",
)

#: ph2dt and hypoDD parameters for the small synthetic catalogs.
SMALL = dict(min_links=2, min_observations=4, min_obs_ct=4, max_distance=200.0)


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
                o.depth - t.depth_km * 1000.0,
            )
        )
    d = np.array(rows)
    assert np.isfinite(d).all()
    d -= d.mean(axis=0)
    return np.hypot(d[:, 0], d[:, 1]), d[:, 2]


@cache
def exact_dataset():
    """Twelve events with exact picks."""
    return make_synthetic_dataset(n_events=12, seed=3)


@cache
def noisy_dataset():
    """Twelve events with 10 ms pick noise."""
    return make_synthetic_dataset(n_events=12, pick_noise=0.01, seed=3)


@cache
def synthetic_arrays():
    """Event, station and pick columns of :func:`exact_dataset`, and the
    picks' rows."""
    dataset = exact_dataset()
    inputs = collect(dataset.catalog, dataset.inventory, dataset.model)
    picks, rows = catalog_picks(inputs)
    return inputs, picks, rows


#: Arrival weights of :func:`with_arrivals`, by pick: ph2dt's flag of a
#: pick to use always (negative, one so small that four decimals would
#: print it as -0.0000) among ordinary weights.
ARRIVAL_WEIGHTS = (1.0, 0.5, 0.25, 0.8, -0.3, 1.0, 0.6, -0.00001)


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
    catalog = dataset.catalog.copy()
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
    event.dat, dt.ct (ph2dt's, of :data:`SMALL`), dt.cc (the same pairs and
    stations with ``dt`` = TT1 - TT2 + OTC, OTC from :data:`OTC` by pair,
    and weight 0.8) and hypoDD.inp with ``data`` and ``params``, its layer
    tops moved by ``top_shift`` km (the events and stations stay).
    """
    import pandas as pd

    import aseis.hypodd as hypodd
    from aseis.hypodd import io

    inputs, picks, _ = synthetic_arrays()
    model = exact_dataset().model
    ids, codes = inputs.events["id"], np.asarray(inputs.codes, dtype=object)
    stations = pd.DataFrame({"code": codes, **inputs.stations})
    columns = ("id", "time", "latitude", "longitude", "depth")
    events = pd.DataFrame({k: inputs.events[k] for k in columns})
    ph2dt = {k: SMALL[k] for k in ("min_links", "min_observations", "max_distance")}
    dt = hypodd.ph2dt(inputs.events, inputs.stations, picks, **ph2dt)["dt"]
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
    io.write_stations(directory / "station.dat", stations)
    io.write_events(directory / "event.dat", events)
    io.write_dt_ct(directory / "dt.ct", ct)
    io.write_dt_cc(directory / "dt.cc", cc)
    files = {
        "dt_ct": "dt.ct",
        "dt_cc": "dt.cc",
        "events": "event.dat",
        "stations": "station.dat",
        "loc": "hypoDD.loc",
        "reloc": "hypoDD.reloc",
    }
    io.write_hypodd_inp(
        directory / "hypoDD.inp",
        files,
        model.depth + top_shift,
        model.vp,
        model.vs,
        data=data,
        **params,
    )


def file_arrays(directory) -> dict:
    """The input files of :func:`write_hypodd_files` as the arrays and
    parameters of relocate_arrays, by the readers alone."""
    import pandas as pd

    from aseis.core.velocity import VelocityModel
    from aseis.hypodd import io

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

    ct = io.read_dt_ct(directory / "dt.ct", events, stations)
    cc = io.read_dt_cc(directory / "dt.cc", events, stations)
    columns = ("id", "time", "latitude", "longitude", "depth")
    return dict(
        events={k: events[k].to_numpy() for k in columns},
        stations={
            k: stations[k].to_numpy() for k in ("latitude", "longitude", "elevation")
        },
        velocity_model=VelocityModel(
            inp["model_top"], inp["model_vp"], inp["model_vs"]
        ),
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
        **{k: inp[k] for k in io.INPUT_PARAMETERS},
    )


def relocate_in_file_frame(directory, kinds=("cc", "ct")) -> dict:
    """The crate run (``relocate``'s ``events`` table) on the raw contents of
    the files of :func:`write_hypodd_files` in ``directory``, layer tops as
    in hypoDD.inp, with the data ``kinds`` given: the frame of the Rust
    oracle tests and of the original program."""
    from aseis._aseis import hypodd as _hypodd

    from aseis.hypodd import io

    arrays = file_arrays(directory)
    model = arrays.pop("velocity_model")
    for kind, key in (("cc", "cross_dt"), ("ct", "catalog_dt")):
        if kind not in kinds:
            del arrays[key]
    top = io.read_hypodd_inp(directory / "hypoDD.inp")["model_top"]
    return _hypodd.relocate(
        arrays.pop("events"), arrays.pop("stations"), top, model.vp, model.vs, **arrays
    )["events"]
