"""
Catalog reading and result rows of `seis.locate.hypodd`, on the shared
event tables (`seis.core.tables`): ObsPy and obsplus pydantic
catalogs and event tables are all accepted.

HypoDD reads event depths, layer tops and station elevations in one
frame whose surface is depth 0: stations below it are put on it, and the
first layer extends upward (its top is not used); the port treats
sources above it as air quakes. seis puts that surface at the top of
the model (``velocity_model.depth[0]``, m below sea level), the datum.
Depths and elevations stay relative to sea level here, as in every
interface of seis; `seis.locate.hypodd.relocate_arrays()` converts them to
the datum once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import seis.io as aio
from seis.core import tables as T
from seis.core import warnings as aw
from seis.core._checks import require_columns
from seis.core._relative import (
    check_differential_times,
    dt_events,
    dt_table,
    station_codes,
    travel_time_differences,
)
from seis.core.select import (
    _preferred_rows,
    phase_codes,
    phase_picks,
    pick_weights,
    reference_origins,
    relative_seconds,
)
from seis.core.stations import (
    StationsLike,
    channel_table,
    first_channels,
    receiver_elevation,
)
from seis.core.times import epoch_seconds
from seis.core.velocity import check_layered_model, require_1d
from seis.locate._relocated import carried_arrivals
from seis.locate.hypodd._warnings import (
    DataDroppedWarning,
    EventSkippedWarning,
    MissingStationWarning,
    PickWeightChangeWarning,
)

PROGRAM = "hypodd"

#: Longest station code of the HypoDD files.
STATION_CODE_LENGTH = 7

#: Status of events that are not given to HypoDD (incomplete origin).
SKIPPED = -1

#: Largest difference (s) between ``dt`` and ``travel_time_1 -
#: travel_time_2`` in a differential time table (the core table rounds
#: travel times to microseconds).
DT_TOLERANCE = 2e-6


#: Whether `PickWeightChangeWarning` was shown.
_weight_change_shown = False


def _warn_weight_change(picks: pd.DataFrame, weight: np.ndarray) -> None:
    """One `PickWeightChangeWarning` per session, when a pick of
    ``picks`` (`seis.core.select.phase_picks()` rows) weighs
    ``weight`` but weighed otherwise under the rule before."""
    global _weight_change_shown
    if _weight_change_shown or not len(picks):
        return
    unc = picks["uncertainty"].to_numpy(dtype=np.float64)
    bounds = 0.5 * (
        picks["lower_uncertainty"].to_numpy(dtype=np.float64)
        + picks["upper_uncertainty"].to_numpy(dtype=np.float64)
    )
    unc = np.where(np.isfinite(unc), unc, bounds)
    known = np.isfinite(unc) & (unc > 0)
    unc = np.where(known, unc, 0.05)
    before = np.minimum(1.0, (0.05 / unc) ** 2)
    changed = int((before != weight).sum())
    if changed:
        _weight_change_shown = True
        aw.warn(
            PickWeightChangeWarning,
            f"{changed} of {len(weight)} picks weigh differently than before "
            "the shared catalog rule: a pick now weighs the time_weight of its "
            "arrival at the reference origin (a negative one is ph2dt's flag "
            "of a pick to use always), else 1, and no longer 1 up to 0.05 s of "
            "pick uncertainty, then (0.05 / uncertainty)**2 (the removed "
            "reference_uncertainty keyword). Set the arrivals' time_weight to "
            "choose the weights. Shown once per session.",
        )


#: What to do instead of giving HypoDD a 3D velocity model.
THREE_D_ALTERNATIVE = (
    "relocate with seis.locate.growclust.relocate and travel-time grids of the 3D "
    "model (grids=)"
)


def model_path(model):
    """A velocity model given as a path, read
    (`seis.io.as_velocity_model()`; a 3D model refused); anything else
    as given."""
    return aio.as_velocity_model(model, program="HypoDD", only_1d=THREE_D_ALTERNATIVE)


def model_columns(model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Layer tops (m below the datum, a new array), vp and vs (m/s, the
    model's own arrays) of a 1D model; 3D models are refused."""
    require_1d(model, "HypoDD", THREE_D_ALTERNATIVE)
    model = check_layered_model(model)
    depth = model["depth"].values
    return depth - depth[0], model["vp"].values, model["vs"].values


def _preferred_magnitudes(tables: T.EventTables) -> pd.Series:
    """The magnitude of each event (preferred, else last; NaN for none),
    indexed by event id."""
    mags = tables.magnitudes
    if not len(mags):
        return pd.Series(np.nan, index=pd.Index(tables.events["event_id"]))
    best = _preferred_rows(mags)
    values = mags["mag"].to_numpy(dtype=np.float64)[best]
    by_event = pd.Series(values, index=pd.Index(mags["event_id"].iloc[best]))
    return by_event.reindex(pd.Index(tables.events["event_id"]))


@dataclass
class Inputs:
    """The events and stations of a catalog in HypoDD's terms."""

    #: The catalog's event tables.
    tables: T.EventTables
    #: Event ids of the events table (one per event of the tables).
    all_ids: np.ndarray
    #: Row in the events table of each event given to HypoDD.
    rows: np.ndarray
    #: Event id of each event given to HypoDD.
    event_ids: np.ndarray
    #: Event columns (``id``: events-table row + 1; time in s since 1970;
    #: depth in m below sea level; errors in m; NaN when unknown).
    events: dict[str, np.ndarray]
    #: Reference origin of each event given to HypoDD, indexed by event id
    #: (`seis.core.select.preferred_origins()`).
    origins: pd.DataFrame
    #: (network, station) of each station row.
    station_keys: list[tuple[str, str]]
    #: HypoDD station code of each station row.
    codes: list[str]
    #: Station columns (elevation in m above sea level).
    stations: dict[str, np.ndarray]
    #: Why each events-table row was skipped ('' for the events given to
    #: HypoDD).
    reasons: list[str]
    #: The reference origin of each events-table row: ``time`` (int64 ns,
    #: the minimum int64 for none), ``latitude``, ``longitude`` and
    #: ``depth`` (m below sea level; NaN for none).
    start: dict[str, np.ndarray]


def _station_rows(stations: StationsLike):
    """One row per network and station: the coordinates of its first
    channel's receiver (`seis.core.stations.first_channels()`; HypoDD has
    one position per station code), the elevation its receiver's
    (`seis.core.stations.receiver_elevation()`)."""
    first = first_channels(channel_table(stations))
    keys = list(
        zip(
            first["network"].astype(str),
            first["station"].astype(str),
            strict=True,
        )
    )
    codes = station_codes(keys, STATION_CODE_LENGTH)

    def column(name):
        return np.ascontiguousarray(
            pd.to_numeric(first[name], errors="coerce").to_numpy(np.float64)
        )

    columns = {
        "latitude": column("latitude"),
        "longitude": column("longitude"),
        "elevation": receiver_elevation(first),
    }
    return keys, [codes[k] for k in keys], columns


#: The columns of an events table (`seis.locate.events_table()`) that
#: HypoDD reads.
EVENT_COLUMNS = ("event_id", "time", "latitude", "longitude", "depth")


def events_input(catalog):
    """``catalog`` as `collect()` reads it: an events table
    (`seis.locate.events_table()`, its columns checked) becomes the event
    tables it is; anything else is returned as given."""
    if isinstance(catalog, pd.DataFrame):
        require_columns(catalog, EVENT_COLUMNS, "events")
        return {"events": catalog}
    return catalog


def collect(catalog, stations: StationsLike, read_picks: bool = True) -> Inputs:
    """
    The events of ``catalog`` (anything `seis.core.tables.to_tables()`
    reads) whose
    reference origin (preferred, else last) has a time, latitude,
    longitude and depth, and the stations, in HypoDD's terms; the other
    events are skipped with an `EventSkippedWarning`. Without
    ``read_picks`` the picks and arrivals are not read (`catalog_picks()`
    then finds none).
    """
    tables = T.to_tables(catalog, read_picks=read_picks)
    ev = tables.events
    ids = ev["event_id"].to_numpy(dtype=object)
    ref = reference_origins(tables)

    def value(name):
        return ref[name].to_numpy(dtype=np.float64)

    ns = ref["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    lat, lon, depth = value("latitude"), value("longitude"), value("depth")
    missing = {
        "time": ns == np.iinfo(np.int64).min,
        "latitude": ~np.isfinite(lat),
        "longitude": ~np.isfinite(lon),
        "depth": ~np.isfinite(depth),
    }
    reasons = []
    for i in range(len(ids)):
        absent = [k for k, m in missing.items() if m[i]]
        if len(absent) == len(missing):
            reasons.append("no origin")
        else:
            reasons.append(f"no {', '.join(absent)} in its origin" if absent else "")
    rows = np.flatnonzero([not r for r in reasons])
    aw.warn_events(
        EventSkippedWarning,
        "without a complete origin skipped (returned unchanged)",
        [f"{ids[i]} ({reasons[i]})" for i in range(len(ids)) if reasons[i]],
    )
    keys, codes, station_columns = _station_rows(stations)
    cols = {
        "id": rows.astype(np.int64) + 1,
        "time": epoch_seconds(ns[rows].astype("datetime64[ns]")),
        "latitude": lat[rows],
        "longitude": lon[rows],
        "depth": depth[rows],
        "magnitude": _preferred_magnitudes(tables).to_numpy(dtype=np.float64)[rows],
        "horizontal_error": value("horizontal_uncertainty")[rows],
        "depth_error": value("depth_uncertainty")[rows],
        "rms": value("standard_error")[rows],
    }
    return Inputs(
        tables=tables,
        all_ids=ids,
        rows=rows,
        event_ids=ids[rows],
        events={k: np.ascontiguousarray(v) for k, v in cols.items()},
        origins=ref.iloc[rows].set_index("event_id", drop=False),
        station_keys=keys,
        codes=codes,
        stations=station_columns,
        reasons=reasons,
        start={"time": ns, "latitude": lat, "longitude": lon, "depth": depth},
    )


def catalog_picks(inputs: Inputs) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """
    The P and S picks (`seis.core.select.phase_picks()`) of the
    events of ``inputs``, the first per event, station and phase, as pick
    columns (time: travel time in s from the event's reference origin;
    weight: `seis.core.select.pick_weights()`), and their rows of
    `seis.core.select.phase_picks()`. Picks without a
    time are left out, and picks at stations without coordinates with one
    `MissingStationWarning`. A `PickWeightChangeWarning` is
    shown once per session when weights differ from the rule before.
    """
    picks = phase_picks(inputs.tables, ("P", "S"))
    event = pd.Index(inputs.event_ids).get_indexer(picks["event_id"])
    station_row = {k: r for r, k in enumerate(inputs.station_keys)}
    keys = list(
        zip(
            picks["network"].to_numpy(dtype=object),
            picks["station"].to_numpy(dtype=object),
            strict=True,
        )
    )
    station = np.array([station_row.get(k, -1) for k in keys], dtype=np.int64)
    time = picks["time"].to_numpy(dtype="datetime64[ns]")
    usable = (event >= 0) & ~np.isnat(time)
    known = station >= 0
    aw.warn_events(
        MissingStationWarning,
        "at stations without coordinates dropped",
        [".".join(keys[k]) for k in np.flatnonzero(usable & ~known)],
        noun="pick(s)",
        count=int((usable & ~known).sum()),
    )
    table = pd.DataFrame(
        {"event": event, "station": station, "phase": picks["phase"].to_numpy()}
    )[usable & known]
    table = table[~table.duplicated(["event", "station", "phase"]).to_numpy()]
    pos = table.index.to_numpy()
    rows = picks.iloc[pos]
    weight = pick_weights(rows["time_weight"])
    _warn_weight_change(rows, weight)
    out = {
        "event": table["event"].to_numpy(np.int64),
        "station": table["station"].to_numpy(np.int64),
        "time": np.ascontiguousarray(relative_seconds(rows, inputs.origins)),
        "weight": weight,
        "phase": phase_codes(table["phase"].to_numpy()),
    }
    return out, rows.reset_index(drop=True)


@dataclass
class Dropped:
    """Differential time rows that HypoDD does not use, by cause."""

    #: Unknown (or skipped) event ids, and the rows of such events.
    events: list = field(default_factory=list)
    event_rows: int = 0
    #: Unknown stations (network.station), and the rows at them.
    stations: list = field(default_factory=list)
    station_rows: int = 0
    #: Rows of known events and stations with a negative weight.
    negative: int = 0

    def warn(self) -> None:
        """At most one warning per cause."""
        aw.warn_events(
            DataDroppedWarning,
            "of unknown (or skipped) events dropped",
            self.events,
            noun="differential time(s)",
            count=self.event_rows,
        )
        aw.warn_events(
            MissingStationWarning,
            "at stations without coordinates dropped",
            self.stations,
            noun="differential time(s)",
            count=self.station_rows,
        )
        if self.negative:
            aw.warn(
                DataDroppedWarning,
                f"{self.negative} differential time(s) with a negative weight not "
                "used: hypoDD uses no weight below 1e-5. (A negative pick weight "
                "is ph2dt's flag of a pick to use always; the tables of seis "
                "weigh a pair (|w1| + |w2|) / 2, never negative.) Give "
                "abs(weight) to use them",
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
    row or none (an empty table is catalog data without rows). They choose
    the default iteration sets (IDAT)."""
    kind = table["kind"].to_numpy(dtype=object)
    is_cc = kind == "cc"
    return ["cc"] * bool(is_cc.any()) + ["ct"] * bool((~is_cc).any() or not len(kind))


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
    events or stations not in ``inputs`` are dropped. Rows with a negative
    weight are kept, and counted: hypoDD does not use them (no weight
    below 1e-5), as the original does. Returns the columns by kind and
    what was dropped.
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
        negative=int((keep & (weight < 0)).sum()),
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


def _comment(row) -> str:
    rms = ", ".join(
        f"rms {k} {v:.4f} s"
        for k, v in (("cc", row.rms_cc), ("ct", row.rms_ct))
        if np.isfinite(v)
    )
    return (
        f"HypoDD cluster {int(row.cluster)}; {row.n_cc_p} P and "
        f"{row.n_cc_s} S cross-correlation, {row.n_ct_p} P and "
        f"{row.n_ct_s} S catalog differential times" + (f"; {rms}" if rms else "")
    )


def results(
    frame: pd.DataFrame, tables: T.EventTables, stations: StationsLike
) -> dict[str, pd.DataFrame]:
    """
    New rows (`seis.core.tables.new_rows()`) of a
    `seis.locate.hypodd.relocate_tables()` table: an origin (depth in m below
    sea level; the errors, 1.96 sigma, as uncertainties at the 95%
    confidence level) that becomes the preferred origin of each relocated
    event, with a comment on its cluster and data and the arrivals of the
    origin it started from (`seis.locate._relocated.carried_arrivals()`:
    the picks, phases and weights in ``tables``, with distances and
    azimuths from the new epicentre to ``stations``), and a comment on each
    event that HypoDD did not relocate. Skipped events get nothing.
    """
    moved = frame[frame["relocated"].to_numpy()]
    h = moved["horizontal_uncertainty"].to_numpy(dtype=np.float64)
    z = moved["depth_uncertainty"].to_numpy(dtype=np.float64)
    t = moved["time_uncertainty"].to_numpy(dtype=np.float64)

    def at_95(x):
        return np.where(np.isfinite(x), 95.0, np.nan)

    origins = T.new_rows(
        "origins",
        PROGRAM,
        event_id=moved["event_id"].to_numpy(dtype=object),
        time=moved["time"].to_numpy(dtype="datetime64[ns]"),
        latitude=moved["latitude"].to_numpy(dtype=np.float64),
        longitude=moved["longitude"].to_numpy(dtype=np.float64),
        depth=moved["depth"].to_numpy(dtype=np.float64),
        depth_type="from location",
        horizontal_uncertainty=h,
        min_horizontal_uncertainty=moved["min_horizontal_uncertainty"].to_numpy(
            dtype=np.float64
        ),
        max_horizontal_uncertainty=moved["max_horizontal_uncertainty"].to_numpy(
            dtype=np.float64
        ),
        azimuth_max_horizontal_uncertainty=moved[
            "azimuth_max_horizontal_uncertainty"
        ].to_numpy(dtype=np.float64),
        preferred_description=np.where(
            np.isfinite(h), "uncertainty ellipse", np.array(None)
        ).astype(object),
        confidence_level=at_95(h),
        depth_uncertainty=z,
        depth_confidence_level=at_95(z),
        time_uncertainty=t,
        time_confidence_level=at_95(t),
        comments=[(_comment(r),) for r in moved.itertuples(index=False)],
    )
    failed = frame[~frame["relocated"].to_numpy() & (frame["status"] != SKIPPED)]
    notes = T.new_rows(
        "events",
        PROGRAM,
        event_id=failed["event_id"].to_numpy(dtype=object),
        comments=[(f"HypoDD (seis): not relocated ({r})",) for r in failed["reason"]],
    )
    arrivals = carried_arrivals(tables, origins, stations, PROGRAM)
    return {"origins": origins, "arrivals": arrivals, "events": notes}


__all__ = [
    "PROGRAM",
    "SKIPPED",
    "Dropped",
    "Inputs",
    "catalog_picks",
    "checked_differential_times",
    "collect",
    "data_kinds",
    "differential_time_columns",
    "dt_frame",
    "model_columns",
    "results",
]
