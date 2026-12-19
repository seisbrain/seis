"""
Catalog reading and result rows of `seis.locate.hypodd`, on the shared
event tables (`seis.core.tables`): ObsPy and pydantic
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

import seis.io as sio
from seis.core import _warn
from seis.core import tables as T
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
    relative_seconds,
    seed_ids,
    usable_origins,
)
from seis.core.stations import (
    StationLookup,
    StationsLike,
    receiver_elevation,
    split_positions,
    warn_split_positions,
)
from seis.core.times import epoch_seconds
from seis.core.velocity import check_layered_model, require_1d
from seis.locate._relocated import carried_arrivals
from seis.warnings import (
    DifferentialTimeSkippedWarning,
    DuplicatePickWarning,
    EventSkippedWarning,
    MissingStationWarning,
    PickSkippedWarning,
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


#: What to do instead of giving HypoDD a 3D velocity model.
THREE_D_ALTERNATIVE = (
    "relocate with seis.locate.growclust.relocate and travel-time grids of the 3D "
    "model (grids=)"
)


def model_path(model):
    """A velocity model given as a path, read
    (`seis.io.as_velocity_model()`; a 3D model refused); anything else
    as given."""
    return sio.as_velocity_model(model, program="HypoDD", only_1d=THREE_D_ALTERNATIVE)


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
    #: (`seis.core.select.usable_origins()`).
    origins: pd.DataFrame
    #: The receivers of the stations given.
    lookup: StationLookup
    #: (network, station) of each station row.
    station_keys: list[tuple[str, str]]
    #: HypoDD station code of each station row.
    codes: list[str]
    #: The receiver of each station row: a row of ``lookup.channels``, the
    #: station's first until `_place()` gives it that of its data.
    receivers: np.ndarray
    #: Station columns of these receivers (elevation in m above sea level).
    stations: dict[str, np.ndarray]
    #: Whether each station row has channels or epochs at several positions.
    moved: np.ndarray
    #: Why each events-table row was skipped ('' for the events given to
    #: HypoDD).
    reasons: list[str]
    #: The reference origin of each events-table row: ``time`` (int64 ns,
    #: the minimum int64 for none), ``latitude``, ``longitude`` and
    #: ``depth`` (m below sea level; NaN for none).
    start: dict[str, np.ndarray]


def _station_columns(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """The station columns of the receivers ``rows`` (of a channel table),
    the elevation `seis.core.stations.receiver_elevation()`'s."""
    return {
        "latitude": np.ascontiguousarray(rows["latitude"].to_numpy(np.float64)),
        "longitude": np.ascontiguousarray(rows["longitude"].to_numpy(np.float64)),
        "elevation": receiver_elevation(rows),
    }


def _require_elevations(inputs: Inputs, station: np.ndarray) -> None:
    """A ValueError for the stations (rows ``station``) without an
    elevation: one at the top of the model would move the events."""
    used = np.unique(station)
    lost = used[~np.isfinite(inputs.stations["elevation"][used])]
    if len(lost):
        names = [".".join(inputs.station_keys[k]) for k in lost]
        more = f" and {len(names) - 5} more" if len(names) > 5 else ""
        raise ValueError(
            f"stations: no elevation for {', '.join(names[:5])}{more}; give it in m "
            "above sea level (0 for sea level), or leave out the differential "
            "times at the station"
        )


def _receivers(inputs: Inputs, rows: pd.DataFrame, times: np.ndarray):
    """
    The station row (of ``inputs.station_keys``) and the receiver (row of
    ``inputs.lookup.channels``) of each of ``rows`` (network, station,
    location and channel), -1 where it has no coordinates: the one
    `seis.core.stations.StationLookup` finds at ``times`` where the station's
    channels or epochs are at several positions, and its first channel
    otherwise, and for rows whose codes or time do not say which (files
    without channel codes), as HypoDD has one position per station.
    """
    station = _station_rows_of(rows, inputs.station_keys)
    receiver = np.append(inputs.receivers, -1)[station]
    moved = np.append(inputs.moved, False)[station]
    if moved.any():
        receiver[moved] = inputs.lookup._resolve_by_station(rows[moved], times[moved])
    found = np.append(inputs.lookup.located, False)[receiver]
    return np.where(found, station, -1), np.where(found, receiver, -1)


def _place(inputs: Inputs, station: np.ndarray, receiver: np.ndarray) -> None:
    """
    Put each station of ``inputs`` at the receiver of its first row
    (HypoDD has one position per station code; a station without rows
    keeps its first channel), with one
    `seis.warnings.StationPositionWarning` for the stations whose rows
    have receivers at different positions.
    """
    used = pd.DataFrame({"station": station, "receiver": receiver})
    used = used[np.append(inputs.moved, False)[station]].drop_duplicates()
    if not len(used):
        return
    names = [".".join(inputs.station_keys[k]) for k in used["station"]]
    warn_split_positions(
        names, inputs.lookup.channels.iloc[used["receiver"]], "station"
    )
    first = used.drop_duplicates("station")
    inputs.receivers = inputs.receivers.copy()
    inputs.receivers[first["station"]] = first["receiver"]
    inputs.stations = _station_columns(inputs.lookup.channels.iloc[inputs.receivers])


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
    longitude and depth, and the stations, in HypoDD's terms (one row per
    network and station); the other events are skipped with an
    `EventSkippedWarning`. Without
    ``read_picks`` the picks and arrivals are not read (`catalog_picks()`
    then finds none).
    """
    tables = T.to_tables(catalog, read_picks=read_picks)
    ev = tables.events
    ids = ev["event_id"].to_numpy(dtype=object)
    ref, usable, missing = usable_origins(tables)

    def value(name):
        return ref[name].to_numpy(dtype=np.float64)

    ns = ref["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    lat, lon, depth = value("latitude"), value("longitude"), value("depth")
    reasons = []
    for i in range(len(ids)):
        absent = [k for k, m in missing.items() if m[i]]
        if len(absent) == len(missing):
            reasons.append("no origin")
        else:
            reasons.append(f"no {', '.join(absent)} in its origin" if absent else "")
    rows = np.flatnonzero(usable)
    _warn.warn_events(
        EventSkippedWarning,
        "without a complete origin skipped (returned unchanged)",
        [f"{ids[i]} ({reasons[i]})" for i in range(len(ids)) if reasons[i]],
    )
    lookup = StationLookup(stations)
    channels = lookup.channels
    names = (channels["network"] + _SEP + channels["station"]).to_numpy(dtype=object)
    receivers = np.flatnonzero(~channels.duplicated(["network", "station"]).to_numpy())
    first = channels.iloc[receivers]
    keys = list(zip(first["network"], first["station"], strict=True))
    codes = station_codes(keys, STATION_CODE_LENGTH)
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
        lookup=lookup,
        station_keys=keys,
        codes=[codes[k] for k in keys],
        receivers=receivers,
        stations=_station_columns(first),
        moved=np.isin(names[receivers], split_positions(names, channels)),
        reasons=reasons,
        start={"time": ns, "latitude": lat, "longitude": lon, "depth": depth},
    )


def catalog_picks(inputs: Inputs) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """
    The P and S picks (`seis.core.select.phase_picks()`) of the
    events of ``inputs``, the first per event, station and phase, as pick
    columns (time: travel time in s from the event's reference origin;
    weight: `seis.core.select.pick_weights()`), and their rows of
    `seis.core.select.phase_picks()`. Picks without a time, at stations
    without coordinates and, of these, second picks of a station and phase
    are left out with one warning each. The stations of ``inputs`` are put
    at the receivers of these picks, at the picks' times (`_place()`).
    """
    picks = phase_picks(inputs.tables, ("P", "S"))
    event = pd.Index(inputs.event_ids).get_indexer(picks["event_id"])
    picks = picks.assign(event=event)[event >= 0]
    timed = picks["time"].notna().to_numpy()
    _warn.warn_events(
        PickSkippedWarning,
        "without a time left out",
        picks.loc[~timed, "resource_id"],
        noun="pick(s)",
        count=int((~timed).sum()),
    )
    picks = picks[timed]
    station, receiver = _receivers(inputs, picks, picks["time"].to_numpy())
    known = station >= 0
    lost = picks[~known]
    _warn.warn_events(
        MissingStationWarning,
        "at stations without coordinates dropped",
        lost["network"] + "." + lost["station"],
        noun="pick(s)",
        count=len(lost),
    )
    picks = picks.assign(row=station, receiver=receiver)[known]
    again = picks.duplicated(["event", "row", "phase"]).to_numpy()
    extra = picks[again]
    _warn.warn_events(
        DuplicatePickWarning,
        "left out (the first P or S pick of an event at a station is used)",
        extra["event_id"] + " " + extra["phase"] + " " + seed_ids(extra),
        noun="duplicate pick(s)",
        count=len(extra),
    )
    rows = picks[~again]
    station = rows["row"].to_numpy(np.int64)
    _place(inputs, station, rows["receiver"].to_numpy(np.int64))
    out = {
        "event": rows["event"].to_numpy(np.int64),
        "station": station,
        "time": np.ascontiguousarray(relative_seconds(rows, inputs.origins)),
        "weight": pick_weights(rows["time_weight"]),
        "phase": phase_codes(rows["phase"].to_numpy()),
    }
    return out, rows.drop(columns=["event", "row", "receiver"]).reset_index(drop=True)


@dataclass
class Dropped:
    """Differential time rows that HypoDD does not use, by cause."""

    #: Unknown (or skipped) event ids, and the rows of such events.
    events: list = field(default_factory=list)
    event_rows: int = 0
    #: Unknown stations (network.station), and the rows at them.
    stations: list = field(default_factory=list)
    station_rows: int = 0
    #: Rows of known events and stations with a negative weight, and with
    #: a weight above 0 but below 1e-5.
    negative: int = 0
    light: int = 0

    def warn(self) -> None:
        """At most one warning per cause."""
        _warn.warn_events(
            DifferentialTimeSkippedWarning,
            "of unknown (or skipped) events dropped",
            self.events,
            noun="differential time(s)",
            count=self.event_rows,
        )
        _warn.warn_events(
            MissingStationWarning,
            "at stations without coordinates dropped",
            self.stations,
            noun="differential time(s)",
            count=self.station_rows,
        )
        parts = []
        if self.negative:
            parts.append(
                f"{self.negative} differential time(s) with a negative weight not "
                "used: no weight below 1e-5 is, as in HypoDD's user guide. (A "
                "negative pick weight "
                "is ph2dt's flag of a pick to use always; the tables of seis "
                "weigh a pair (|w1| + |w2|) / 2, never negative.) Give "
                "abs(weight) to use them"
            )
        if self.light:
            parts.append(
                f"{self.light} differential time(s) with a weight above 0 but below "
                "1e-5 not used, as in HypoDD's user guide"
            )
        if parts:
            _warn.warn(DifferentialTimeSkippedWarning, "; ".join(parts))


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
    events or stations not in ``inputs`` are dropped, and the stations of
    ``inputs`` are put at the receivers of the others, at the origin times
    of their first events (`_place()`); one that needs an elevation and has
    none is a ValueError. Rows with a negative weight, or one
    above 0 but below 1e-5, are kept, and counted: the crate drops them when
    it reads them (no weight below 1e-5; the original drops them at its
    first iteration set with a cutoff, PORTING.md). Returns the columns by
    kind and what was dropped.
    """
    events = dt_events(table, inputs.event_ids)
    e1, e2, events_ok = events.event_1, events.event_2, events.known
    sta = np.full(len(table), -1, dtype=np.int64)
    at = inputs.origins["time"].to_numpy()[e1[events_ok]]
    sta[events_ok], receiver = _receivers(inputs, table[events_ok], at)
    keep = events_ok & (sta >= 0)
    _place(inputs, sta[keep], receiver[receiver >= 0])
    no_station = events_ok & (sta < 0)
    unknown = table.loc[no_station, ["network", "station"]].drop_duplicates()
    stations = sorted(f"{n}.{c}" for n, c in unknown.itertuples(index=False))
    weight = table["weight"].to_numpy(np.float64)
    _require_elevations(inputs, sta[keep & (weight >= 1e-5)])
    dropped = Dropped(
        events=events.unknown,
        event_rows=int((~events_ok).sum()),
        stations=stations,
        station_rows=int(no_station.sum()),
        negative=int((keep & (weight < 0)).sum()),
        light=int((keep & (weight > 0) & (weight < 1e-5)).sum()),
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
    sea level; the errors as uncertainties at the 95% confidence level: 1.96
    sigma, and the horizontal ellipse 2.4477 sigma, 95% in two dimensions) that
    becomes the preferred origin of each relocated event, with seis's own
    ``cluster``, ``cluster_size``, ``n_dt_p`` and ``n_dt_s``, a comment on its
    cluster and data and the arrivals of the origin it started from
    (`seis.locate._relocated.carried_arrivals()`: the picks, phases and weights
    in ``tables``, with distances and azimuths from the new epicentre to
    ``stations``), and a comment on each event that HypoDD did not relocate.
    Skipped events get nothing.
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
        **{
            k: moved[k].to_numpy(dtype=np.float64)
            for k in ("cluster", "cluster_size", "n_dt_p", "n_dt_s")
        },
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
