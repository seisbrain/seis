"""
HypoDD's arrays from event, station and differential-time tables, and the result
rows from its arrays.

HypoDD reads event depths, layer tops and station elevations in one frame whose
surface is depth 0: stations below it are put on it, and sources above it are air
quakes. `seis.locate.hypodd.relocate()` puts that surface at the top of the
velocity model; here depths and elevations are from sea level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from seis._seis import hypodd as _hypodd
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import require_columns
from seis.core._keys import keys
from seis.core._relative import (
    check_differential_times,
    dt_events,
    dt_table,
    travel_time_differences,
)
from seis.core.geo import gps2dist_azimuth, wrap_longitude
from seis.core.select import (
    first_picks,
    phase_codes,
    phase_picks,
    pick_weights,
    relative_seconds,
    timed_picks,
    usable_origins,
)
from seis.core.stations import (
    StationsLike,
    at_sea_level,
    channel_table,
    first_channels,
    receiver_elevation,
)
from seis.core.times import epoch_seconds
from seis.locate._relocated import carried_arrivals
from seis.warnings import (
    DataSkippedWarning,
    EventSkippedWarning,
    LocationFailedWarning,
    MissingStationWarning,
)

PROGRAM = "hypodd"

#: Largest difference (s) between ``dt`` and ``travel_time_1 -
#: travel_time_2`` in a differential time table (the core table rounds
#: travel times to microseconds).
DT_TOLERANCE = 2e-6

#: Factor from HypoDD's east and north errors, 1.96 standard deviations each,
#: to the semi-axes of the horizontal ellipse that holds 95% of a bivariate
#: normal with uncorrelated east and north errors (HypoDD gives no covariance):
#: sqrt(-2 ln 0.05) = 2.4477 standard deviations. Per-axis 1.96 sigma would
#: hold 1 - exp(-1.96**2 / 2) = 85.4%.
_ELLIPSE_95 = math.sqrt(-2.0 * math.log(0.05)) / 1.96

#: Event statuses (``EVENT_STATUS``): an impossible place or time, no time left
#: after the selection, and of a cluster that failed numerically.
_INVALID, _NO_TIME, _CLUSTER_FAILED = 2, 5, 9

#: The weight below which the crate does not use a differential time.
MIN_WEIGHT = 1e-5

#: The columns of a ``schedule``, in the order of a line of hypoDD.inp.
SCHEDULE_COLUMNS = (
    "n_iterations",
    "weight_cc_p",
    "weight_cc_s",
    "max_residual_cc",
    "max_separation_cc",
    "weight_ct_p",
    "weight_ct_s",
    "max_residual_ct",
    "max_separation_ct",
    "damping",
)


def schedule_frame(sets: np.ndarray) -> pd.DataFrame:
    """The binding's iteration sets as a ``schedule``."""
    frame = pd.DataFrame(sets, columns=list(SCHEDULE_COLUMNS))
    return frame.astype({"n_iterations": "int64"})


def schedule_array(schedule: pd.DataFrame) -> np.ndarray:
    """The binding's iteration sets of a ``schedule``. ``ValueError`` for a
    column that it hasn't."""
    require_columns(schedule, SCHEDULE_COLUMNS, "schedule")
    for name in schedule.columns:
        if name not in SCHEDULE_COLUMNS:
            there = ", ".join(SCHEDULE_COLUMNS)
            raise ValueError(f"schedule: no column {name!r}; there are {there}")
    return schedule[list(SCHEDULE_COLUMNS)].to_numpy(np.float64)


def check_weights(schedule: pd.DataFrame, columns: dict[str, dict]) -> None:
    """``ValueError`` if no iteration of ``schedule`` has a weight for any of the
    times given (`differential_time_columns()`): the events would be relocated by
    no time at all."""
    used = [
        f"weight_{kind}_{phase}"
        for kind, of in columns.items()
        for phase, code in (("p", 0), ("s", 1))
        if ((of["phase"] == code) & (of["weight"] >= MIN_WEIGHT)).any()
    ]
    if used and not schedule.loc[schedule["n_iterations"] > 0, used].any(axis=None):
        raise ValueError(
            "schedule: no set of iterations has a weight for the differential times "
            f"given ({', '.join(used)})"
        )


@dataclass
class Inputs:
    """The events and stations of a catalog in HypoDD's terms."""

    #: The catalog's event tables.
    tables: T.EventTables
    #: Event id of each event given to HypoDD.
    event_ids: np.ndarray
    #: Event columns (``id``: events-table row + 1; time in s since 1970;
    #: depth in m below sea level).
    events: dict[str, np.ndarray]
    #: Reference origin of each event given to HypoDD, indexed by event id
    #: (`seis.core.select.usable_origins()`).
    origins: pd.DataFrame
    #: (network, station) of each station row.
    station_keys: list[tuple[str, str]]
    #: The latitude, longitude and receiver elevation (m above sea level) of
    #: each station row (`seis.core.stations.first_channels()`).
    stations: dict[str, np.ndarray]


def collect(
    tables: T.EventTables, stations: StationsLike, data: pd.DataFrame | None = None
) -> Inputs:
    """
    The events whose reference origin (preferred, else last) has a time,
    latitude, longitude and depth, and the stations of ``data`` (rows with
    network and station: the picks, by default), one row per network and
    station, at its first listed channel; the other events are skipped with an
    `EventSkippedWarning`.
    """
    ids = tables.events["event_id"].to_numpy(dtype=object)
    ref, usable, missing = usable_origins(tables)
    skipped = []
    for i in np.flatnonzero(~usable):
        absent = [k for k, m in missing.items() if m[i]]
        none = len(absent) == len(missing)
        why = "no origin" if none else f"no {', '.join(absent)} in its origin"
        skipped.append(f"{ids[i]} ({why})")
    _warn.warn_events(
        EventSkippedWarning,
        "without a complete origin left out (returned unchanged)",
        skipped,
    )
    used = keys(tables.picks if data is None else data, "network", "station")
    first = at_sea_level(first_channels(channel_table(stations), used))
    rows = np.flatnonzero(usable)
    ref = ref.iloc[rows].set_index("event_id", drop=False)
    return Inputs(
        tables=tables,
        event_ids=ids[rows],
        events={
            "id": rows.astype(np.int64) + 1,
            "time": epoch_seconds(ref["time"].to_numpy(dtype="datetime64[ns]")),
            **{k: _floats(ref[k]) for k in ("latitude", "longitude", "depth")},
        },
        origins=ref,
        station_keys=list(zip(first["network"], first["station"], strict=True)),
        stations={
            "latitude": _floats(first["latitude"]),
            "longitude": _floats(first["longitude"]),
            "elevation": receiver_elevation(first),
        },
    )


def _floats(column: pd.Series) -> np.ndarray:
    return np.ascontiguousarray(column.to_numpy(np.float64))


def catalog_picks(inputs: Inputs) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """
    The P and S picks (`seis.core.select.phase_picks()`) of the
    events of ``inputs``, the first per event, station and phase
    (`seis.core.select.first_picks()`), as pick columns (time: travel time in
    s from the event's reference origin; weight:
    `seis.core.select.pick_weights()`), and their rows of
    `seis.core.select.phase_picks()`. Picks without a time, at stations
    without coordinates and, of these, second picks of a station and phase
    are left out with one warning each.
    """
    picks = phase_picks(inputs.tables.select(inputs.event_ids), ("P", "S"))
    event = pd.Index(inputs.event_ids).get_indexer(picks["event_id"])
    picks = timed_picks(picks.assign(event=event))
    station = _station_rows_of(picks, inputs.station_keys)
    known = station >= 0
    lost = picks[~known]
    _warn.warn_events(
        MissingStationWarning,
        "at stations without coordinates left out",
        lost["network"] + "." + lost["station"],
        noun="pick(s)",
        count=len(lost),
    )
    rows = first_picks(picks.assign(row=station)[known])
    out = {
        "event": rows["event"].to_numpy(np.int64),
        "station": rows["row"].to_numpy(np.int64),
        "time": np.ascontiguousarray(relative_seconds(rows, inputs.origins)),
        "weight": pick_weights(rows["time_weight"]),
        "phase": phase_codes(rows["phase"].to_numpy()),
    }
    return out, rows.drop(columns=["event", "row"]).reset_index(drop=True)


@dataclass
class Dropped:
    """Differential time rows that HypoDD does not use, by cause."""

    #: Unknown (or skipped) event ids, and the rows of such events.
    events: list = field(default_factory=list)
    event_rows: int = 0
    #: Unknown stations (network.station), and the rows at them.
    stations: list = field(default_factory=list)
    station_rows: int = 0

    def warn(self) -> None:
        """At most one warning per cause."""
        _warn.warn_events(
            DataSkippedWarning,
            "of unknown or left-out events left out",
            self.events,
            noun="differential time(s)",
            count=self.event_rows,
        )
        _warn.warn_events(
            MissingStationWarning,
            "at stations without coordinates left out",
            self.stations,
            noun="differential time(s)",
            count=self.station_rows,
        )


#: Separator of network and station codes in station keys.
_SEP = "\x1f"


def _station_rows_of(table: pd.DataFrame, keys: list) -> np.ndarray:
    """The row in ``keys`` ((network, station) pairs) of the station of each
    row of ``table`` (-1 where none), looked up once per distinct station."""
    pairs = table["network"].astype("str") + _SEP + table["station"].astype("str")
    codes, uniques = pd.factorize(pairs)
    known = pd.Index([f"{n}{_SEP}{c}" for n, c in keys], dtype=object)
    rows = known.get_indexer(np.asarray(uniques, dtype=object))
    # (a missing code, -1, is no station rather than the last one)
    return np.where(codes < 0, -1, rows[codes] if len(rows) else -1).astype(np.int64)


def checked_differential_times(dt: pd.DataFrame) -> pd.DataFrame:
    """
    A differential time table checked and normalized
    (`seis.locate.check_differential_times()`: catalog rows of
    ``kind`` "ct", cross-correlation rows "cc"), with ``travel_time_1`` and
    ``travel_time_2`` for HypoDD's catalog data: those of the table where a
    catalog row has both (they must agree with ``dt``, before any
    ``origin_time_correction``: a ValueError otherwise), else ``dt`` and 0,
    which hypoDD uses alike (only their difference counts). Checked before
    the catalog is read.
    """
    table = check_differential_times(dt)
    if "kind" not in table.columns:
        raise ValueError(
            'differential times: the column kind is missing: add .assign(kind="ct") to '
            'times of catalogs, .assign(kind="cc") to those of cross-correlation'
        )
    require_columns(table, ("weight",), "differential times")
    if not len(table):
        raise ValueError(
            "differential times: nothing to relocate, as the table has no rows: it is "
            "of a single event, of a selection that matches none, or of limits "
            "(min_obs, max_separation, maxdist) that leave no pair"
        )
    values = table["dt"].to_numpy(np.float64)
    if {"travel_time_1", "travel_time_2"} <= set(table.columns):
        tt1 = table["travel_time_1"].to_numpy(np.float64)
        tt2 = table["travel_time_2"].to_numpy(np.float64)
        # (missing travel times are not given; infinite ones are checked)
        given = (table["kind"] == "ct").to_numpy() & ~np.isnan(tt1) & ~np.isnan(tt2)
        bad = np.flatnonzero(given & ~(np.abs(tt1 - tt2 - values) <= DT_TOLERANCE))
        if len(bad):
            raise ValueError(
                f"catalog differential times: dt differs from travel_time_1 - "
                f"travel_time_2 in {len(bad)} row(s) (first at position "
                f"{bad[0]}); drop the travel_time columns after editing dt"
            )
    else:
        given = np.zeros(len(table), dtype=bool)
        tt1 = tt2 = values
    return table.assign(
        travel_time_1=np.where(given, tt1, values),
        travel_time_2=np.where(given, tt2, 0.0),
    )


def data_kinds(table: pd.DataFrame) -> list[str]:
    """The kinds of data a checked table (`checked_differential_times()`)
    gives hypoDD: "cc" with a cross-correlation row, "ct" with a catalog
    row (IDAT)."""
    return sorted(set(table["kind"]))


def differential_time_columns(
    table: pd.DataFrame, inputs: Inputs
) -> tuple[dict[str, dict[str, np.ndarray]], Dropped]:
    """
    The catalog ("ct") and cross-correlation ("cc") columns of hypoDD of a
    checked table (`checked_differential_times()`), for each of its
    `data_kinds()`. ``dt`` (with the catalog rows' travel times) and
    ``weight`` are used (``cc`` is not). The ``origin_time_correction`` is
    applied here (`seis.core._relative.travel_time_differences()`, DT -
    OTC as hypoDD applies it), to ``dt`` and to the catalog rows'
    ``travel_time_1``, so hypoDD gets no correction of its own. Rows of
    events or stations not in ``inputs`` are dropped. (The crate drops weights
    below 1e-5 when it reads them; the original at its first iteration set with a
    cutoff, PORTING.md.) Returns the columns by kind and what was dropped.
    """
    events = dt_events(table, inputs.event_ids)
    e1, e2, events_ok = events.event_1, events.event_2, events.known
    sta = _station_rows_of(table, inputs.station_keys)
    keep = events_ok & (sta >= 0)
    no_station = events_ok & (sta < 0)
    unknown = table.loc[no_station, ["network", "station"]].drop_duplicates()
    stations = sorted(f"{n}.{c}" for n, c in unknown.itertuples(index=False))
    weight = table["weight"].to_numpy(np.float64)
    dropped = Dropped(
        events=events.unknown,
        event_rows=int((~events_ok).sum()),
        stations=stations,
        station_rows=int(no_station.sum()),
    )
    is_cc = (table["kind"] == "cc").to_numpy()
    phase = phase_codes(table["phase"])
    corrected = travel_time_differences(table)
    out = {}
    for kind in data_kinds(table):
        rows = keep & (is_cc == (kind == "cc"))
        columns = {
            "event_1": e1[rows],
            "event_2": e2[rows],
            "station": sta[rows],
            "phase": phase[rows],
            "weight": weight[rows],
        }
        if kind == "ct":
            shift = corrected - table["dt"].to_numpy(np.float64)
            tt1 = table["travel_time_1"].to_numpy(np.float64) + shift
            columns["travel_time_1"] = tt1[rows]
            columns["travel_time_2"] = table["travel_time_2"].to_numpy(np.float64)[rows]
        else:
            columns["dt"] = corrected[rows]
        out[kind] = columns
    return out, dropped


def out_of_reach(
    inputs: Inputs, status: np.ndarray, columns: dict[str, dict], limit: float
) -> np.ndarray:
    """Which events of the ``status`` `_NO_TIME` have times in ``columns``, but none
    of a station within ``limit`` (m) of the mean epicentre."""
    lost, timed = status == _NO_TIME, np.zeros(len(status), dtype=bool)
    if not lost.any():
        return lost
    lat, lon = (inputs.events[k][status != _INVALID] for k in ("latitude", "longitude"))
    middle = lat.mean(), lon[0] + wrap_longitude(lon - lon[0]).mean()
    st = inputs.stations
    near = gps2dist_azimuth(*middle, st["latitude"], st["longitude"])[0] <= limit
    for times in columns.values():
        for event in (times["event_1"], times["event_2"]):
            timed[event] = True
            lost[event[near[times["station"]]]] = False
    return lost & timed


def dt_frame(dt: dict, picks: pd.DataFrame, travel_times) -> pd.DataFrame:
    """The differential time table (`seis.core._relative.dt_table()`)
    of ph2dt's ``dt`` columns, whose ``pick_1`` and ``pick_2`` are rows of
    ``picks`` (`catalog_picks()`) with ``travel_times``, and their
    weights; with travel_time_1 and travel_time_2 added."""
    p1, p2 = dt["pick_1"], dt["pick_2"]
    return dt_table(picks, travel_times, p1, p2, weight=dt["weight"]).assign(
        travel_time_1=dt["travel_time_1"],
        travel_time_2=dt["travel_time_2"],
    )


def _at_95(error: pd.Series) -> np.ndarray:
    """The confidence level of each ``error``: none of one that isn't known."""
    return np.where(np.isfinite(error), 95.0, np.nan)


def _comment(row) -> str:
    rms = "".join(
        f"; rms {k} {v:.4f} s"
        for k, v in (("cc", row.rms_cc), ("ct", row.rms_ct))
        if np.isfinite(v)
    )
    return (
        f"HypoDD cluster {row.cluster}; {row.n_cc_p} P and "
        f"{row.n_cc_s} S cross-correlation, {row.n_ct_p} P and "
        f"{row.n_ct_s} S catalog differential times{rms}; "
        f"condition number {row.condition:.0f}"
    )


def result_rows(
    inputs: Inputs,
    out: dict,
    stations: StationsLike,
    columns: dict[str, dict],
    limit: float,
) -> dict:
    """
    The new ``origins`` of the relocated events, with the ``arrivals`` of the
    origins they started from, and the ``events`` rows with a comment that says
    why another was not relocated, from the binding's results ``out`` for the
    times in ``columns`` and a ``max_station_distance`` of ``limit``.
    """
    ev = pd.DataFrame(out["events"]).assign(event_id=inputs.event_ids)
    far = out_of_reach(inputs, ev["status"].to_numpy(), columns, limit)
    failed = ev[ev["status"] != 0]
    ev = ev[ev["status"] == 0].reset_index(drop=True)
    last = out["iterations"]  # (a cluster's iterations in order: the last counts)
    condition = dict(zip(last["cluster"], last["cnd"], strict=True))
    ev["condition"] = ev["cluster"].map(condition)
    ex, ey = ev["x_error"] * _ELLIPSE_95, ev["y_error"] * _ELLIPSE_95
    # (an iteration without data of one direction has no error of it)
    ellipse = np.isfinite(ex) & np.isfinite(ey)
    ex, ey = ex.where(ellipse), ey.where(ellipse)
    origins = T.new_rows(
        "origins",
        PROGRAM,
        event_id=ev["event_id"].to_numpy(dtype=object),
        time=np.round(ev["time"].to_numpy() * 1e9).astype("datetime64[ns]"),
        **ev[["latitude", "longitude", "depth"]],
        depth_type="from location",
        min_horizontal_uncertainty=np.minimum(ex, ey),
        max_horizontal_uncertainty=np.maximum(ex, ey),
        horizontal_uncertainty=np.maximum(ex, ey),
        azimuth_max_horizontal_uncertainty=np.where(
            ellipse, np.where(ex >= ey, 90.0, 0.0), np.nan
        ),
        preferred_description=np.where(ellipse, "uncertainty ellipse", ""),
        confidence_level=_at_95(ex),
        depth_uncertainty=ev["z_error"],
        depth_confidence_level=_at_95(ev["z_error"]),
        time_uncertainty=ev["time_error"],
        time_confidence_level=_at_95(ev["time_error"]),
        cluster=ev["cluster"],
        cluster_size=ev.groupby("cluster")["cluster"].transform("size"),
        n_dt_p=ev["n_cc_p"] + ev["n_ct_p"],
        n_dt_s=ev["n_cc_s"] + ev["n_ct_s"],
        comments=[_comment(row) for row in ev.itertuples()],
    )
    messages = dict(
        zip(
            out["clusters"]["number"],
            out["clusters"]["message"].to_pylist(),
            strict=True,
        )
    )
    # (the message is of a cluster that failed, not of events that left it)
    why = [
        f"no station within max_station_distance={limit:g} m"
        if beyond
        else _hypodd.EVENT_STATUS[status]
        + (f": {messages[cluster]}" if status == _CLUSTER_FAILED else "")
        for status, cluster, beyond in zip(
            failed["status"], failed["cluster"], far[failed.index], strict=True
        )
    ]
    # (how far the middle of the events that stayed moved, in the cluster of the most)
    change = pd.DataFrame({c: ev[c] - ev[f"initial_{c}"] for c in "xyz"})
    shift = change.groupby(ev["cluster"]).mean().pow(2).sum(axis=1).pow(0.5)
    shift = shift[shift.index.isin(failed["cluster"])]
    if len(failed):
        pairs = zip(failed["event_id"], why, strict=True)
        items = [f"{e} ({w})" for e, w in pairs]
        message = _warn.warning_message("not relocated", items)
        if len(shift):
            message = (
                f"the rest of cluster {shift.idxmax()} moved {shift.max():.0f} m as a "
                "whole: if that is more than the catalog can be off, leave out the "
                f"events that were not relocated and run again. {message}"
            )
        _warn.warn(LocationFailedWarning, message)
    notes = T.new_rows(
        "events",
        PROGRAM,
        event_id=failed["event_id"].to_numpy(dtype=object),
        comments=[(f"HypoDD: not relocated ({w})",) for w in why],
    )
    arrivals = carried_arrivals(inputs.tables, origins, stations, PROGRAM)
    return {"origins": origins, "arrivals": arrivals, "events": notes}
