"""
Reading and writing the HypoDD files (User Guide to HypoDD Version 2.1b,
Waldhauser, 06/2012, extending USGS Open-File Report 01-113):
station.dat, phase.dat, event.dat, dt.ct, dt.cc, ph2dt.inp, hypoDD.inp
and the outputs hypoDD.reloc (and .loc), hypoDD.res and hypoDD.sta.

`read_inputs()` reads hypoDD.inp and its input files as the keywords of
`seis.locate.hypodd.relocate()` (analysis-ready). The other readers
read one file as written (raw): DataFrames of the file's columns, with
times in s since 1970 (UTC), depths, distances and location errors in m
(the files' km converted on reading and writing), velocities in m/s,
elevations in m and phases as "P" or "S"; differential time tables refer to
events by the files' integer ids and to stations by code. Each takes a
``path`` (a path, ``bytes`` or a file object, compressed or not) or
``text=``. Writers take what the functions of `seis.locate.hypodd` take or
the readers' tables and write to ``path`` last: a path (written atomically) or a
binary file object. The files hold integer event ids: number the events of a
catalog first (`seis.io.number_events()`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TypeGuard

import numpy as np
import pandas as pd

from seis._seis import hypodd as _hypodd
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import floats, require_columns
from seis.core._keys import is_path
from seis.core._params import check_settings, takes_settings
from seis.core._relative import check_differential_times
from seis.core._schema import EventsAndPicks
from seis.core.earth import LayeredModel, ModelLike, model_for
from seis.core.select import (
    PHASE_CODES,
    _located_origins,
    phase_codes,
    preferred_magnitudes,
)
from seis.core.stations import (
    StationsLike,
    at_sea_level,
    channel_table,
    first_channels,
    receiver_elevation,
)
from seis.core.times import epoch_seconds
from seis.io import _api
from seis.io._ids import integer_ids
from seis.io._source import open_source, write_text
from seis.locate.hypodd._catalog import (
    checked_differential_times,
    schedule_array,
    schedule_frame,
)
from seis.locate.hypodd.core import _HYPODD, _PH2DT
from seis.warnings import DataSkippedWarning, MissingStationWarning


def _parsed(parse, path, text, *args):
    """``parse(text, *args)`` of a reader's file; its ``ValueError`` names
    the file when the file has a name."""
    src = open_source(path, text=text)
    try:
        return parse(src.text(), *args)
    except ValueError as e:
        if src.name.startswith("<"):
            raise
        raise ValueError(f"{src.name}: {e}") from e


def _text(values) -> pd.api.extensions.ExtensionArray:
    """A binding's text column (pyarrow large_string) as a pandas ``str``
    array, without a copy."""
    return pd.array(values, dtype="str")


def _phase_labels(codes: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(codes) == PHASE_CODES["S"], "S", "P")


def _floats(frame: pd.DataFrame, names) -> dict[str, np.ndarray]:
    """The columns ``names`` of ``frame`` as contiguous arrays."""
    return {n: np.ascontiguousarray(floats(frame[n], n)) for n in names}


_EVENT_FLOATS = (
    "time",
    "latitude",
    "longitude",
    "depth",
    "magnitude",
    "horizontal_error",
    "depth_error",
    "rms",
)


def _event_columns(events: pd.DataFrame) -> dict[str, np.ndarray]:
    """The arrays of a table of `read_events()`. Its ids must be integers or their
    decimal text (`seis.io.number_events()` numbers others)."""
    require_columns(events, ("id", *_EVENT_FLOATS[:4]), "events", _EVENT_FLOATS)
    there = [name for name in _EVENT_FLOATS if name in events]
    return {"id": integer_ids(events["id"], "id"), **_floats(events, there)}


def _is_own(table, name: str, own: str, shared: str) -> TypeGuard[pd.DataFrame]:
    """Whether ``table`` is one of this module's readers, by its column ``own`` in
    place of ``shared``, that of every program. ``ValueError`` for one with both."""
    if not isinstance(table, pd.DataFrame) or own not in table:
        return False
    if shared in table:
        raise ValueError(f"{name}: must have the column {own} or {shared}, not both")
    return True


def _event_table(catalog) -> pd.DataFrame:
    """The table of `read_events()`, or the located events of a catalog as one."""
    if _is_own(catalog, "events", "id", "event_id"):
        return catalog
    tables = T.to_tables(catalog, read_picks=False)
    origins = _located_origins(tables)
    magnitudes = preferred_magnitudes(tables).reindex(origins["event_id"])
    return pd.DataFrame(
        {
            "id": origins["event_id"],
            "time": epoch_seconds(origins["time"].to_numpy(dtype="datetime64[ns]")),
            **origins[["latitude", "longitude", "depth"]],
            "magnitude": magnitudes.to_numpy(np.float64),
        }
    )


def _station_table(stations: StationsLike) -> pd.DataFrame:
    """The table of `read_stations()`, or other stations as one, each at its first
    listed channel, as `seis.locate.hypodd.relocate()` takes them."""
    if is_path(stations):
        stations = _api._read("stations", stations, whole=True)
    if _is_own(stations, "stations", "code", "station"):
        return stations
    first = at_sea_level(first_channels(channel_table(stations)))
    _require_one_network(first)
    return pd.DataFrame(
        {
            "code": first["station"],
            **first[["latitude", "longitude"]],
            "elevation": receiver_elevation(first),
        }
    )


def _require_one_network(table: pd.DataFrame) -> None:
    """``ValueError`` if two stations of ``table`` have one code: HypoDD's files
    have no networks."""
    stations = table[["network", "station"]].drop_duplicates()
    twice = stations["station"][stations["station"].duplicated()]
    if len(twice):
        raise ValueError(
            f"station {twice.iloc[0]} is in several networks, which HypoDD's files "
            "do not have: give each station a code of its own"
        )


def _codes(stations: StationsLike) -> list[str]:
    """The codes of `_station_table()`."""
    return [str(code) for code in _station_table(stations)["code"]]


def read_stations(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read station.dat as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns code, latitude, longitude and elevation (m).
    """
    d = _parsed(_hypodd.parse_stations, path, text)
    d["code"] = _text(d["code"])
    return pd.DataFrame(
        {k: d[k] for k in ("code", "latitude", "longitude", "elevation")}
    )


def write_stations(stations: StationsLike, path) -> None:
    """
    Write station.dat.

    Parameters
    ----------
    stations : path, Inventory or pandas.DataFrame
        The stations of `seis.locate.hypodd.relocate()`, or the table of
        `read_stations()`. The file has no networks: a code in two of them is
        an error.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    table = _station_table(stations)
    where = ("latitude", "longitude", "elevation")
    require_columns(table, where, "stations")
    text = _hypodd.format_stations(_codes(table), _floats(table, where))
    write_text(path, text)


def read_events(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read event.dat as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns id, time (s since 1970), latitude, longitude, depth (m), magnitude,
        horizontal_error, depth_error (m) and rms (s).
    """
    d = _parsed(_hypodd.parse_events, path, text)
    return pd.DataFrame({k: d[k] for k in ("id", *_EVENT_FLOATS)})


def write_events(catalog, path) -> None:
    """
    Write event.dat.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        The catalog of `seis.locate.hypodd.relocate()`, or the table of
        `read_events()`, whose last four columns are optional. Latitudes and
        longitudes are written to 1e-4 degrees (10 m), as ph2dt does.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    columns = _event_columns(_event_table(catalog))
    write_text(path, _hypodd.format_events(columns))


def read_phase(
    path=None, *, text: str | None = None, stations: StationsLike
) -> EventsAndPicks:
    """
    Read phase.dat as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.
    stations : path, Inventory or pandas.DataFrame
        The stations of `write_stations()`; picks or rows at other stations are
        dropped.

    Returns
    -------
    events : pandas.DataFrame
        The events, as `read_events()` gives them.
    picks : pandas.DataFrame
        Columns event_id, station (code), time (travel time, s), weight and
        phase.

    Warns
    -----
    MissingStationWarning
        Picks at stations not in ``stations``, left out: one warning with
        their number and the stations' codes.
    """
    codes = _codes(stations)
    d = _parsed(_hypodd.parse_phase, path, text, codes)
    _warn.warn_events(
        MissingStationWarning,
        "without coordinates left out",
        d["unknown_stations"],
        noun=f"pick(s) at {len(d['unknown_stations'])} station(s)",
        count=d["unknown_station_picks"],
    )
    e, p = d["events"], d["picks"]
    events = pd.DataFrame({k: e[k] for k in ("id", *_EVENT_FLOATS)})
    picks = pd.DataFrame(
        {
            "event_id": e["id"][p["event"]],
            "station": np.asarray(codes, dtype=object)[p["station"]]
            if len(p["station"])
            else np.array([], dtype=object),
            "time": p["time"],
            "weight": p["weight"],
            "phase": _phase_labels(p["phase"]),
        }
    )
    return EventsAndPicks(events, picks)


def write_phase(events: pd.DataFrame, picks: pd.DataFrame, path) -> None:
    """
    Write phase.dat.

    Parameters
    ----------
    events : pandas.DataFrame
        Events, as `read_events()` gives them.
    picks : pandas.DataFrame
        Picks, as `read_phase()` gives them.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    ev = _event_columns(events)
    row = {int(i): k for k, i in enumerate(ev["id"])}
    codes = sorted(set(picks["station"].astype(str)))
    code_row = {c: k for k, c in enumerate(codes)}
    try:
        event = np.array(
            [row[int(i)] for i in integer_ids(picks["event_id"], "event_id")],
            dtype=np.int64,
        )
    except KeyError as e:
        raise ValueError(f"pick of unknown event id {e.args[0]}") from None
    cols = {
        "event": event,
        "station": np.array(
            [code_row[str(c)] for c in picks["station"]], dtype=np.int64
        ),
        "time": picks["time"].to_numpy(np.float64),
        "weight": picks["weight"].to_numpy(np.float64),
        "phase": phase_codes(picks["phase"]),
    }
    write_text(path, _hypodd.format_phase(ev, cols, codes))


def _dt_frame(parse, path, text, events, stations, kind: str) -> pd.DataFrame:
    """The table of a file of differential times, which ``parse`` reads."""
    require_columns(events, ("id",), "events")
    _is_own(events, "events", "id", "event_id")  # (an error for one with both)
    ids = np.ascontiguousarray(events["id"].to_numpy(np.int64))
    codes = _codes(stations)
    d = _parsed(parse, path, text, ids, codes)
    frame = {
        "id_1": ids[d["event_1"]],
        "id_2": ids[d["event_2"]],
        "station": np.asarray(codes, dtype=object)[d["station"]]
        if len(d["station"])
        else np.array([], dtype=object),
    }
    if kind == "ct":
        frame["travel_time_1"] = d["travel_time_1"]
        frame["travel_time_2"] = d["travel_time_2"]
    else:
        frame["dt"] = d["dt"]
    frame["weight"] = d["weight"]
    frame["phase"] = _phase_labels(d["phase"])
    if kind == "cc":
        frame["origin_time_correction"] = d["origin_time_correction"]
    return pd.DataFrame(frame)


def read_dt_ct(
    path=None,
    *,
    text: str | None = None,
    events: pd.DataFrame,
    stations: StationsLike,
) -> pd.DataFrame:
    """
    Read dt.ct as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.
    events : pandas.DataFrame
        Events, as `read_events()` gives them; rows of other events are dropped.
    stations : path, Inventory or pandas.DataFrame
        The stations of `write_stations()`; picks or rows at other stations are
        dropped.

    Returns
    -------
    pandas.DataFrame
        Columns id_1, id_2, station (code), travel_time_1, travel_time_2 (s), weight and
        phase.
    """
    return _dt_frame(_hypodd.parse_dt_ct, path, text, events, stations, "ct")


def read_dt_cc(
    path=None,
    *,
    text: str | None = None,
    events: pd.DataFrame,
    stations: StationsLike,
) -> pd.DataFrame:
    """
    Read dt.cc as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.
    events : pandas.DataFrame
        Events, as `read_events()` gives them; rows of other events are dropped.
    stations : path, Inventory or pandas.DataFrame
        The stations of `write_stations()`; picks or rows at other stations are
        dropped.

    Returns
    -------
    pandas.DataFrame
        Columns id_1, id_2, station (code), dt (s), weight, phase and
        origin_time_correction (s; NaN for unknown, written as -999).
    """
    return _dt_frame(_hypodd.parse_dt_cc, path, text, events, stations, "cc")


def _dt_rows(dt: pd.DataFrame, kind: str) -> pd.DataFrame:
    """The rows of ``kind`` of a table of `seis.locate.hypodd.relocate()`, as
    `read_dt_ct()` or `read_dt_cc()` gives them, with its own ``id_1`` and ``id_2``
    where it has them; a table of theirs as it is."""
    if "event_id_1" not in dt:
        return dt
    table = checked_differential_times(dt)
    _require_one_network(table)
    if {"id_1", "id_2"} <= set(dt):
        table = table.assign(
            event_id_1=dt["id_1"].to_numpy(), event_id_2=dt["id_2"].to_numpy()
        )
    table = table[table["kind"] == kind]
    if not len(table):
        raise ValueError(f"differential times: no row is of the kind {kind!r}")
    otc = np.zeros(len(table))
    if "origin_time_correction" in table:
        otc = table["origin_time_correction"].fillna(0.0).to_numpy()
    return table.rename(columns={"event_id_1": "id_1", "event_id_2": "id_2"}).assign(
        # (dt.ct has no correction)
        travel_time_1=table["travel_time_1"] - otc,
        origin_time_correction=otc,
    )


def _dt_columns(dt: pd.DataFrame, floats: tuple[str, ...]):
    id_1, id_2 = integer_ids(dt["id_1"], "id_1"), integer_ids(dt["id_2"], "id_2")
    ids = np.unique(np.concatenate([id_1, id_2]))
    codes = sorted(set(dt["station"].astype(str)))
    code_row = {c: k for k, c in enumerate(codes)}
    cols = {
        "event_1": np.searchsorted(ids, id_1).astype(np.int64),
        "event_2": np.searchsorted(ids, id_2).astype(np.int64),
        "station": np.array([code_row[str(c)] for c in dt["station"]], dtype=np.int64),
        "phase": phase_codes(dt["phase"]),
    }
    for k in floats:
        if k in dt.columns:
            cols[k] = np.ascontiguousarray(dt[k].to_numpy(np.float64))
    return cols, np.ascontiguousarray(ids), codes


def write_dt_ct(differential_times: pd.DataFrame, path) -> None:
    """
    Write dt.ct.

    Parameters
    ----------
    differential_times : pandas.DataFrame
        The differential times of `seis.locate.hypodd.relocate()`, of which
        those of ``kind`` "ct" are written, or the table of `read_dt_ct()`.
        Columns ``id_1`` and ``id_2`` are the events' numbers, if there are any.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    dt = _dt_rows(differential_times, "ct")
    cols, ids, codes = _dt_columns(dt, ("travel_time_1", "travel_time_2", "weight"))
    write_text(path, _hypodd.format_dt_ct(cols, ids, codes))


def write_dt_cc(differential_times: pd.DataFrame, path) -> None:
    """
    Write dt.cc.

    Parameters
    ----------
    differential_times : pandas.DataFrame
        The differential times of `seis.locate.hypodd.relocate()`, of which
        those of ``kind`` "cc" are written, or the table of `read_dt_cc()`,
        whose origin_time_correction is optional, 0 when missing. Columns
        ``id_1`` and ``id_2`` are the events' numbers, if there are any.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    dt = _dt_rows(differential_times, "cc")
    cols, ids, codes = _dt_columns(dt, ("dt", "weight", "origin_time_correction"))
    write_text(path, _hypodd.format_dt_cc(cols, ids, codes))


def read_ph2dt_inp(path=None, *, text: str | None = None) -> dict:
    """
    Read ph2dt.inp as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    dict
        ``station_file``, ``phase_file`` and the options and the ``settings`` of
        `seis.locate.hypodd.ph2dt_differential_times()`.
    """
    return _with_settings(_parsed(_hypodd.parse_ph2dt_inp, path, text), _PH2DT)


def _with_settings(inp: dict, names) -> dict:
    """``inp`` with its values of ``names`` in ``settings``."""
    out = {k: v for k, v in inp.items() if k not in names}
    return out | {"settings": {k: inp[k] for k in names}}


@takes_settings(_PH2DT)
def write_ph2dt_inp(
    station_file: str,
    phase_file: str,
    path,
    *,
    max_separation: float = 10000.0,
    max_neighbors: int = 10,
    min_obs: int = 8,
    max_obs: int = 50,
    settings: Mapping | None = None,
) -> None:
    """
    Write ph2dt.inp.

    Parameters
    ----------
    station_file : str
        Name of the station file (at least two characters).
    phase_file : str
        Name of the phase file.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    max_separation, max_neighbors, min_obs, max_obs, settings : optional
        As in `seis.locate.hypodd.ph2dt_differential_times()`. Without a
        ``minlnk``, the file has the ``min_obs`` for it: with less, ph2dt makes
        other pairs than that function.
    """
    text = _hypodd.format_ph2dt_inp(
        station_file,
        phase_file,
        max_separation=max_separation,
        max_neighbors=max_neighbors,
        min_obs=min_obs,
        max_obs=max_obs,
        **check_settings(settings, _PH2DT),
    )
    write_text(path, text)


def read_hypodd_inp(path=None, *, text: str | None = None) -> dict:
    """
    Read hypoDD.inp (version 2) as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    dict
        ``files`` (file names by key: dt_cc, dt_ct, events, stations, loc, reloc, sta,
        res, src; None when not given), the ``velocity_model``, the options and the
        ``settings`` of `seis.locate.hypodd.relocate()`, and what only the file has:
        ``data`` ("cc", "ct" or "both"), ``phases`` ("P", "S" or "PS"), ``cluster``
        (0 for all) and ``event_ids`` (empty for all). `read_inputs()` reads the
        files too.
    """
    out = _with_settings(_parsed(_hypodd.parse_hypodd_inp, path, text), _HYPODD)
    top, vp, vs = (out.pop(f"model_{k}") for k in ("top", "vp", "vs"))
    return out | {
        "velocity_model": LayeredModel(depth_min=top, vp=vp, vs=vs),
        "schedule": schedule_frame(out["schedule"]),
    }


@takes_settings(_HYPODD)
def write_hypodd_inp(
    files: dict,
    velocity_model: ModelLike,
    path,
    *,
    data: str,
    max_station_distance: float = 150000.0,
    min_obs: int = 8,
    schedule: pd.DataFrame | None = None,
    solver: str = "svd",
    start_from: str = "catalog",
    settings: Mapping | None = None,
    phases: str = "PS",
    cluster: int = 0,
    event_ids=(),
) -> None:
    """
    Write hypoDD.inp (version 2).

    Parameters
    ----------
    files : dict
        File names by key, as `read_hypodd_inp()` gives them, such as
        ``{"events": "event.dat", "stations": "station.dat", "dt_ct": "dt.ct"}``.
    velocity_model : LayeredModel, pandas.DataFrame or path-like
        A `seis.LayeredModel`, a table of layers, or a file of a model. hypoDD's
        surface is depth 0, whatever its first ``depth_min``.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    data : str
        "cc", "ct" or "both": the differential times that hypoDD reads.
    max_station_distance, min_obs, schedule, solver, start_from, settings : optional
        As in `seis.locate.hypodd.relocate()`.
    phases : str, default "PS"
        "P", "S" or "PS".
    cluster : int, default 0
        Relocate one cluster, 0 for all.
    event_ids : array_like of int, optional
        Relocate these events; without it, all.
    """
    model = model_for("HypoDD", velocity_model).to_frame()
    text = _hypodd.format_hypodd_inp(
        files,
        *(model[k].to_numpy() for k in ("depth_min", "vp", "vs")),
        data=data,
        max_station_distance=max_station_distance,
        min_obs=min_obs,
        schedule=None if schedule is None else schedule_array(schedule),
        solver=solver,
        start_from=start_from,
        **check_settings(settings, _HYPODD),
        phases=phases,
        cluster=cluster,
        event_ids=integer_ids(event_ids, "event_ids"),
    )
    write_text(path, text)


def _velocity_model_of(model: LayeredModel, name: str) -> pd.DataFrame:
    """
    The layers of the ``velocity_model`` of `read_hypodd_inp()` (``name`` names the
    file in error messages), with the first layer top at 0, where ``relocate`` puts
    hypoDD's surface (see `read_inputs()`). ``ValueError`` for another layer
    top at or above depth 0.
    """
    layers = model.to_frame()
    top = layers["depth_min"].to_numpy(copy=True)
    if len(top) > 1 and top[1] <= 0.0:
        raise ValueError(
            f"{name} has a layer top other than the first at or above depth 0 "
            f"({top[1]} m), where relocate puts hypoDD's surface"
        )
    top[0] = 0.0  # (hypoDD.inp has at least one layer)
    return layers.assign(depth_min=top)


def read_inputs(path) -> dict:
    """
    Read hypoDD.inp and its input files as the keywords of
    `seis.locate.hypodd.relocate()`.

    ``hdd.relocate(**hdd.io.read_inputs("hypoDD.inp"))`` relocates what the
    compiled hypoDD would with that file. All clusters are read, also where the
    file selects one (CID): each has its number in the result, and is relocated
    alone by selecting its events.

    Parameters
    ----------
    path : str or os.PathLike
        The hypoDD.inp file on disk. Relative file names in it are read
        from its directory.

    Returns
    -------
    dict
        ``catalog`` (`seis.core.tables.EventTables` of the events, whose ids are
        the file's numbers as text), ``stations`` (of network ``""``),
        ``velocity_model``, ``differential_times`` (the
        [differential times](../user-guide/io.qmd#differential-times) that IDAT
        and IPHA select: dt.ct as rows of ``kind`` "ct", dt.cc as rows of ``kind``
        "cc" with OTC as ``origin_time_correction``), the options and the
        ``settings``.

    Raises
    ------
    ValueError
        An event selection (ID lines), which ``relocate`` does not take (see
        Notes), a missing file name for the data selected, or a
        layer top other than the first at or above depth 0.

    Warns
    -----
    DataSkippedWarning
        Cross-correlation times of unknown origin time correction (OTC
        -999), dropped as hypoDD drops them.

    Notes
    -----
    hypoDD's surface is depth 0, whatever the top of its first layer, so the
    ``velocity_model`` starts at 0. Rows of events or stations not in event.dat
    or station.dat are dropped, as `read_dt_ct()` does. ``min_obs`` is OBSCC or
    OBSCT, or their sum where IDAT selects both kinds of data, as hypoDD adds them.
    ``cc`` is NaN: dt.cc holds weights, not correlation coefficients, so
    `seis.locate.growclust.relocate()` needs a ``fill_cc`` for them.

    An event selection (ID lines) is
    relocating only those events: ``catalog.select(event_ids)`` and the rows
    of ``differential_times`` whose two events are among them.
    """
    path = Path(path)
    inp = read_hypodd_inp(path)
    if len(inp["event_ids"]):
        raise ValueError(
            f"{path} selects {len(inp['event_ids'])} event(s) (ID lines): remove "
            "the lines, and keep only those events in the catalog and their rows "
            "(event_id_1 and event_id_2) in differential_times"
        )

    def file(key: str) -> Path:
        name = inp["files"][key]
        if not name:
            raise ValueError(f"{path} names no {key} file")
        return path.parent / name

    model = LayeredModel(**_velocity_model_of(inp["velocity_model"], str(path)))
    # (In the order of their ids: relocate numbers events by row, and clusters
    # of one size are numbered by the numbers of their events.)
    events = read_events(file("events")).sort_values(
        "id", kind="stable", ignore_index=True
    )
    stations = read_stations(file("stations"))
    table = events[["id", "time", "latitude", "longitude", "depth"]]
    out: dict = {
        "catalog": T.to_tables(table.rename(columns={"id": "event_id"})),
        "stations": pd.DataFrame(
            {"network": "", **stations.rename(columns={"code": "station"})}
        ),
        "velocity_model": model,
        **{
            k: inp[k]
            for k in (
                "max_station_distance",
                "min_obs",
                "schedule",
                "solver",
                "start_from",
                "settings",
            )
        },
    }
    tables = []
    if inp["data"] != "cc":
        ct = read_dt_ct(file("dt_ct"), events=events, stations=stations)
        dt = ct["travel_time_1"] - ct["travel_time_2"]
        tables.append(
            _relative_table(ct, dt, "ct").assign(
                travel_time_1=ct["travel_time_1"], travel_time_2=ct["travel_time_2"]
            )
        )
    if inp["data"] != "ct":
        cc = read_dt_cc(file("dt_cc"), events=events, stations=stations)
        otc = cc["origin_time_correction"]
        if otc.isna().any():
            unknown = otc.isna().to_numpy()
            pairs = cc.loc[unknown, ["id_1", "id_2"]].drop_duplicates()
            _warn.warn(
                DataSkippedWarning,
                f"{int(unknown.sum())} cross-correlation time(s) of "
                f"{len(pairs)} event pair(s) with an unknown origin time "
                "correction (OTC -999) left out, as hypoDD does",
            )
            cc, otc = cc[~unknown], otc[~unknown]
        tables.append(
            _relative_table(cc, cc["dt"], "cc").assign(
                origin_time_correction=otc.to_numpy(np.float64)
            )
        )
    times = check_differential_times(pd.concat(tables, ignore_index=True))
    out["differential_times"] = times[times["phase"].isin(list(inp["phases"]))]
    return out


def _relative_table(dt: pd.DataFrame, values: pd.Series, kind: str) -> pd.DataFrame:
    """A differential time table of `seis.core._relative` (no
    network, location, channel or correlation) of ``kind`` from a table of
    `read_dt_ct()` or `read_dt_cc()`."""
    return pd.DataFrame(
        {
            "event_id_1": dt["id_1"].to_numpy(),
            "event_id_2": dt["id_2"].to_numpy(),
            "network": "",
            "station": dt["station"].to_numpy(),
            "location": "",
            "channel": "",
            "phase": dt["phase"].to_numpy(),
            "dt": values.to_numpy(np.float64),
            "weight": dt["weight"].to_numpy(np.float64),
            "kind": pd.array([kind] * len(dt), dtype="str"),
            "cc": np.nan,
        }
    )


_RELOC_COLUMNS = (
    "id",
    "latitude",
    "longitude",
    "depth",
    "x",
    "y",
    "z",
    "x_error",
    "y_error",
    "z_error",
    "time",
    "magnitude",
    "n_cc_p",
    "n_cc_s",
    "n_ct_p",
    "n_ct_s",
    "rms_cc",
    "rms_ct",
    "cluster",
)


def read_reloc(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read hypoDD.reloc or hypoDD.loc as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns id, latitude, longitude, depth (m), x, y, z (m from the cluster
        centroid), x_error, y_error, z_error (m), time (s since 1970), magnitude, the
        numbers of differential times used, rms_cc and rms_ct (s; -9 for none, NaN in
        .loc) and cluster.
    """
    d = _parsed(_hypodd.parse_reloc, path, text)
    return pd.DataFrame({k: d[k] for k in _RELOC_COLUMNS})


def read_res(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read hypoDD.res as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns station, dt, id_1, id_2, kind (1 cc P, 2 cc S, 3 ct P, 4 ct S),
        weight_apriori, residual (s), weight and separation (m).
    """
    d = _parsed(_hypodd.parse_res, path, text)
    d["station"] = _text(d["station"])
    return pd.DataFrame(
        {
            k: d[k]
            for k in (
                "station",
                "dt",
                "id_1",
                "id_2",
                "kind",
                "weight_apriori",
                "residual",
                "weight",
                "separation",
            )
        }
    )


def read_sta(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read hypoDD.sta as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns station, latitude, longitude, the numbers of differential times, rms_cc,
        rms_ct (s) and cluster.
    """
    d = _parsed(_hypodd.parse_sta, path, text)
    d["station"] = _text(d["station"])
    return pd.DataFrame(
        {
            k: d[k]
            for k in (
                "station",
                "latitude",
                "longitude",
                "n_cc_p",
                "n_cc_s",
                "n_ct_p",
                "n_ct_s",
                "rms_cc",
                "rms_ct",
                "cluster",
            )
        }
    )


__all__ = [
    "read_dt_cc",
    "read_dt_ct",
    "read_events",
    "read_hypodd_inp",
    "read_inputs",
    "read_ph2dt_inp",
    "read_phase",
    "read_reloc",
    "read_res",
    "read_sta",
    "read_stations",
    "write_dt_cc",
    "write_dt_ct",
    "write_events",
    "write_hypodd_inp",
    "write_ph2dt_inp",
    "write_phase",
    "write_stations",
]
