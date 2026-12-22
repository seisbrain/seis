"""
Reading and writing the HypoDD files (User Guide to HypoDD Version 2.1b,
Waldhauser, 06/2012, extending USGS Open-File Report 01-113):
station.dat, phase.dat, event.dat, dt.ct, dt.cc, ph2dt.inp, hypoDD.inp
and the outputs hypoDD.reloc (and .loc), hypoDD.res and hypoDD.sta.

`read_inputs()` reads hypoDD.inp and its input files as the keywords of
`seis.locate.hypodd.relocate_tables()` (analysis-ready). The other readers
read one file as written (raw): DataFrames of the file's columns, with
times in s since 1970 (UTC), depths, distances and location errors in m
(the files' km converted on reading and writing), velocities in m/s,
elevations in m and phases as "P" or "S"; differential time tables refer to
events by the files' integer ids and to stations by code. Each takes a
``path`` (a path, ``bytes`` or a file object, compressed or not) or
``text=``. Writers take the readers' tables and write to ``path`` last: a
path (written atomically) or a binary file object.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from seis._seis import hypodd as _hypodd
from seis.core import _warn
from seis.core._relative import check_differential_times
from seis.core.select import PHASE_CODES, phase_codes
from seis.core.velocity import layered_model
from seis.io._ids import integer_ids
from seis.io._source import open_source, write_text
from seis.warnings import DifferentialTimeSkippedWarning, MissingStationWarning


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


def _columns(frame: pd.DataFrame, names: dict[str, type]) -> dict[str, np.ndarray]:
    """The columns ``names`` of ``frame`` as contiguous arrays of their
    types; event ids (``np.int64``) must be integers or their decimal text
    (`seis.io.number_events()` numbers others)."""
    missing = [n for n in names if n not in frame.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    return {
        n: integer_ids(frame[n], n)
        if t is np.int64
        else np.ascontiguousarray(frame[n].to_numpy(t))
        for n, t in names.items()
    }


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
    out = _columns(
        events,
        {
            "id": np.int64,
            "time": np.float64,
            "latitude": np.float64,
            "longitude": np.float64,
            "depth": np.float64,
        },
    )
    for k in _EVENT_FLOATS[4:]:
        if k in events.columns:
            out[k] = np.ascontiguousarray(events[k].to_numpy(np.float64))
    return out


def _station_columns(stations: pd.DataFrame) -> tuple[list[str], dict[str, np.ndarray]]:
    cols = _columns(
        stations,
        {"latitude": np.float64, "longitude": np.float64, "elevation": np.float64},
    )
    if "code" not in stations.columns:
        raise ValueError("missing columns ['code']")
    return [str(c) for c in stations["code"]], cols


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


def write_stations(stations: pd.DataFrame, path) -> None:
    """
    Write station.dat.

    Parameters
    ----------
    stations : pandas.DataFrame
        Columns code, latitude, longitude and elevation (m).
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    codes, cols = _station_columns(stations)
    write_text(path, _hypodd.format_stations(codes, cols))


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


def write_events(events: pd.DataFrame, path) -> None:
    """
    Write event.dat.

    Parameters
    ----------
    events : pandas.DataFrame
        The columns of `read_events()`; the last four are optional.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(path, _hypodd.format_events(_event_columns(events)))


def read_phase(
    path=None, *, text: str | None = None, stations: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read phase.dat as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.
    stations : pandas.DataFrame
        Stations, as `read_stations()` gives them; picks or rows at other stations
        are dropped.

    Returns
    -------
    tuple of pandas.DataFrame
        The events (as `read_events()`) and the picks: columns event_id, station
        (code), time (travel time, s), weight and phase.

    Warns
    -----
    MissingStationWarning
        Picks at stations not in ``stations``, dropped: one warning with
        their number and the stations' codes.
    """
    codes = [str(c) for c in stations["code"]]
    d = _parsed(_hypodd.parse_phase, path, text, codes)
    _warn.warn_events(
        MissingStationWarning,
        "without coordinates, dropped",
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
    return events, picks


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


def _dt_frame(d: dict, ids: np.ndarray, codes: list[str], kind: str) -> pd.DataFrame:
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
    stations: pd.DataFrame,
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
    stations : pandas.DataFrame
        Stations, as `read_stations()` gives them; picks or rows at other stations
        are dropped.

    Returns
    -------
    pandas.DataFrame
        Columns id_1, id_2, station (code), travel_time_1, travel_time_2 (s), weight and
        phase.
    """
    ids = np.ascontiguousarray(events["id"].to_numpy(np.int64))
    codes = [str(c) for c in stations["code"]]
    return _dt_frame(
        _parsed(_hypodd.parse_dt_ct, path, text, ids, codes), ids, codes, "ct"
    )


def read_dt_cc(
    path=None,
    *,
    text: str | None = None,
    events: pd.DataFrame,
    stations: pd.DataFrame,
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
    stations : pandas.DataFrame
        Stations, as `read_stations()` gives them; picks or rows at other stations
        are dropped.

    Returns
    -------
    pandas.DataFrame
        Columns id_1, id_2, station (code), dt (s), weight, phase and
        origin_time_correction (s; NaN for unknown, written as -999).
    """
    ids = np.ascontiguousarray(events["id"].to_numpy(np.int64))
    codes = [str(c) for c in stations["code"]]
    return _dt_frame(
        _parsed(_hypodd.parse_dt_cc, path, text, ids, codes), ids, codes, "cc"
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


def write_dt_ct(dt: pd.DataFrame, path) -> None:
    """
    Write dt.ct.

    Parameters
    ----------
    dt : pandas.DataFrame
        The columns of `read_dt_ct()`.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    cols, ids, codes = _dt_columns(dt, ("travel_time_1", "travel_time_2", "weight"))
    write_text(path, _hypodd.format_dt_ct(cols, ids, codes))


def write_dt_cc(dt: pd.DataFrame, path) -> None:
    """
    Write dt.cc.

    Parameters
    ----------
    dt : pandas.DataFrame
        The columns of `read_dt_cc()`; origin_time_correction is optional, 0 when
        missing.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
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
        ``station_file``, ``phase_file`` and the parameters of
        `seis.locate.hypodd.ph2dt_differential_times_arrays()`.
    """
    return dict(_parsed(_hypodd.parse_ph2dt_inp, path, text))


def write_ph2dt_inp(station_file: str, phase_file: str, path, **params) -> None:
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
    **params
        Parameters of
        `seis.locate.hypodd.ph2dt_differential_times_arrays()`; ``None`` or
        missing for the defaults.
    """
    write_text(path, _hypodd.format_ph2dt_inp(station_file, phase_file, **params))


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
        res, src; None when not given), ``data`` ("cc", "ct" or "both"), ``model_top``
        (m), ``model_vp``, ``model_vs`` (m/s) and the parameters of
        `seis.locate.hypodd.relocate_arrays()`. `read_inputs()` reads the files too.
    """
    return dict(_parsed(_hypodd.parse_hypodd_inp, path, text))


def write_hypodd_inp(
    files: dict, model_top, model_vp, model_vs, path, *, data: str, **params
) -> None:
    """
    Write hypoDD.inp (version 2).

    Parameters
    ----------
    files : dict
        File names by key, as `read_hypodd_inp()` gives them.
    model_top : array_like
        Layer tops (m).
    model_vp : array_like
        P velocities (m/s).
    model_vs : array_like
        S velocities (m/s).
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    data : str
        "cc", "ct" or "both" (IDAT).
    **params
        Parameters of `seis.locate.hypodd.relocate_arrays()`.
    """
    if params.get("iterations") is not None:
        params["iterations"] = np.asarray(params["iterations"], dtype=np.float64)
    if params.get("event_ids") is not None:
        params["event_ids"] = integer_ids(params["event_ids"], "event_ids")
    write_text(
        path,
        _hypodd.format_hypodd_inp(
            files,
            np.asarray(model_top, dtype=np.float64),
            np.asarray(model_vp, dtype=np.float64),
            np.asarray(model_vs, dtype=np.float64),
            data=data,
            **params,
        ),
    )


def _velocity_model_of(inp: dict, name: str) -> xr.Dataset:
    """
    The 1D model of hypoDD.inp (`read_hypodd_inp()`'s ``inp``; ``name``
    names the file in error messages), with the first layer top at 0, where
    ``relocate_tables`` puts hypoDD's surface (see `read_inputs()`).
    ``ValueError`` for another layer top at or above depth 0.
    """
    top = np.array(inp["model_top"], dtype=np.float64)
    if len(top) > 1 and top[1] <= 0.0:
        raise ValueError(
            f"{name} has a layer top other than the first at or above depth 0 "
            f"({top[1]} m), where relocate_tables puts hypoDD's surface"
        )
    top[0] = 0.0  # (hypoDD.inp has at least one layer)
    return layered_model(top, inp["model_vp"], inp["model_vs"])


#: The hypoDD.inp parameters that `read_inputs()` passes on, under the
#: names of `seis.locate.hypodd.relocate_tables()`.
INPUT_PARAMETERS = (
    "phases",
    "max_centroid_distance",
    "min_obs_cc",
    "min_obs_ct",
    "min_pair_station_distance",
    "max_pair_station_distance",
    "max_azimuthal_gap",
    "start",
    "solver",
    "remove_airquakes",
    "iterations",
)


def read_inputs(path) -> dict:
    """
    Read hypoDD.inp and its input files as the keywords of
    `seis.locate.hypodd.relocate_tables()`.

    ``hdd.relocate_tables(**hdd.io.read_inputs("hypoDD.inp"))`` relocates
    what the compiled hypoDD would with that file.

    Parameters
    ----------
    path : str or os.PathLike
        The hypoDD.inp file on disk. Relative file names in it are read
        from its directory.

    Returns
    -------
    dict
        ``catalog`` (``{"events": table}``: event_id (the file's number as
        text, as in the differential times), time (s since 1970),
        latitude, longitude, depth (m)), ``stations`` (network, empty;
        station, latitude, longitude, elevation (m)),
        ``velocity_model``, ``differential_times`` (the differential time
        table of the [io guide](../user-guide/io.qmd#differential-times),
        with the data that IDAT selects: dt.ct as rows of ``kind`` "ct",
        with their travel_time_1 and travel_time_2, and dt.cc as rows of
        ``kind`` "cc", with DT as ``dt`` and OTC as
        ``origin_time_correction``) and the parameters of
        `INPUT_PARAMETERS`.

    Raises
    ------
    ValueError
        A cluster (CID) or event (ID) selection, which ``relocate_tables`` does
        not take (see Notes), a missing file name for the data selected, or a
        layer top other than the first at or above depth 0.

    Warns
    -----
    DifferentialTimeSkippedWarning
        Cross-correlation times of unknown origin time correction (OTC
        -999), dropped as hypoDD drops them.

    Notes
    -----
    hypoDD reads event depths, layer tops and station elevations in one
    frame whose surface is depth 0: stations below it are put on it, and
    the first layer extends upward, so the first top is not used
    (black-box findings; see the crate's PORTING.md). ``relocate_tables`` puts
    that surface at the top of ``velocity_model``, so the model returned
    has its first top at 0 and the other tops as in the file; depths and
    elevations are those of the files (in m). A cross-correlation time
    keeps the file's DT as ``dt`` and its OTC as ``origin_time_correction``,
    which ``relocate_tables`` subtracts, DT - OTC, as hypoDD does. Rows of
    events or stations not in event.dat or station.dat are dropped, as
    `read_dt_ct()` does. The kinds of rows in ``differential_times`` are the
    data used; when IDAT selects both and one file gives no rows (dt.cc with
    only unknown OTCs, say), the other kind's ``min_obs_cc`` or
    ``min_obs_ct`` is the sum of the two, hypoDD's link threshold for both.
    ``cc`` is NaN (none measured): dt.cc holds weights, not correlation
    coefficients, so give the cross-correlation rows their ``cc`` before
    passing the table to `seis.locate.growclust.relocate()`, which reads NaN
    as a correlation of 1.0.

    A cluster selection (CID k) is relocating every cluster and keeping
    those rows of the result whose ``cluster`` is k: clusters are numbered
    from the same data either way (largest first; those of one size by their
    events' ids, in whose order the events are returned) and each is
    relocated on its own, so cluster k comes out the same. An event selection (ID
    lines) is relocating only those events: keep their rows of
    ``catalog["events"]`` and the rows of ``differential_times`` whose two
    events are among them. `seis.locate.hypodd.relocate_arrays()` takes both
    selections (``cluster``, ``event_ids``).
    """
    path = Path(path)
    inp = read_hypodd_inp(path)
    if inp["cluster"] != 0:
        k = inp["cluster"]
        raise ValueError(
            f"{path} selects cluster {k} (CID), which relocate_tables does not "
            "take: relocate every cluster (CID 0; each is relocated on its own, "
            f"so cluster {k} is relocated the same) and keep the result's rows "
            f"of cluster == {k}, or use relocate_arrays(..., cluster={k})"
        )
    if len(inp["event_ids"]):
        raise ValueError(
            f"{path} selects {len(inp['event_ids'])} event(s) (ID lines), which "
            "relocate_tables does not take: without the ID lines, keep only "
            "those events in catalog['events'] and their rows (event_id_1 and "
            "event_id_2) in differential_times, or use "
            "relocate_arrays(..., event_ids=...)"
        )

    def file(key: str) -> Path:
        name = inp["files"][key]
        if not name:
            raise ValueError(f"{path} names no {key} file")
        return path.parent / name

    model = _velocity_model_of(inp, str(path))
    # (In the order of their ids: the functions on tables number events by
    # row, and clusters of one size are numbered by the numbers of their
    # events.)
    events = read_events(file("events")).sort_values(
        "id", kind="stable", ignore_index=True
    )
    stations = read_stations(file("stations"))
    out: dict = {
        "catalog": {
            "events": pd.DataFrame(
                {
                    # (text ids, as in every events and differential
                    # time table; the files' numbers)
                    "event_id": pd.array(events["id"].astype(str), dtype="str"),
                    "time": events["time"],
                    "latitude": events["latitude"],
                    "longitude": events["longitude"],
                    "depth": events["depth"],
                }
            )
        },
        "stations": pd.DataFrame(
            {
                "network": "",
                "station": stations["code"],
                "latitude": stations["latitude"],
                "longitude": stations["longitude"],
                "elevation": stations["elevation"],
            }
        ),
        "velocity_model": model,
        **{k: inp[k] for k in INPUT_PARAMETERS},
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
                DifferentialTimeSkippedWarning,
                f"{int(unknown.sum())} cross-correlation time(s) of "
                f"{len(pairs)} event pair(s) with an unknown origin time "
                "correction (OTC -999) dropped, as hypoDD drops them",
            )
            cc, otc = cc[~unknown], otc[~unknown]
        tables.append(
            _relative_table(cc, cc["dt"], "cc").assign(
                origin_time_correction=otc.to_numpy(np.float64)
            )
        )
    out["differential_times"] = check_differential_times(
        pd.concat(tables, ignore_index=True)
    )
    if len(tables) == 2 and not all(len(t) for t in tables):
        # The kinds in the table are the data used; with one kind left, its
        # link threshold is hypoDD's for both kinds, their sum.
        left = "min_obs_cc" if len(tables[1]) else "min_obs_ct"
        out[left] = inp["min_obs_cc"] + inp["min_obs_ct"]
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
            "cc": np.nan,
            "kind": pd.array([kind] * len(dt), dtype="str"),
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


def write_reloc(results: dict, events: dict, path) -> None:
    """
    Write hypoDD.reloc.

    Parameters
    ----------
    results : dict
        ``relocate_arrays(...)["events"]``.
    events : dict
        The ``events`` given to `seis.locate.hypodd.relocate_arrays()`.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(path, _hypodd.format_reloc(results, events))


def write_loc(results: dict, events: dict, path) -> None:
    """
    Write hypoDD.loc, the initial locations.

    Parameters
    ----------
    results : dict
        ``relocate_arrays(...)["events"]``.
    events : dict
        The ``events`` given to `seis.locate.hypodd.relocate_arrays()`.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(path, _hypodd.format_loc(results, events))


def write_res(residuals: dict, ids, codes, path) -> None:
    """
    Write hypoDD.res.

    Parameters
    ----------
    residuals : dict
        ``relocate_arrays(...)["residuals"]``.
    ids : array_like
        The event ids of the input rows.
    codes : sequence of str
        The station codes of the input rows.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(
        path,
        _hypodd.format_res(residuals, integer_ids(ids, "ids"), [str(c) for c in codes]),
    )


def write_sta(residuals: dict, codes, stations: dict, path) -> None:
    """
    Write hypoDD.sta.

    Parameters
    ----------
    residuals : dict
        ``relocate_arrays(...)["stations"]``.
    codes : sequence of str
        The station codes of the input rows.
    stations : dict
        The ``stations`` given to `seis.locate.hypodd.relocate_arrays()`.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(path, _hypodd.format_sta(residuals, [str(c) for c in codes], stations))


__all__ = [
    "INPUT_PARAMETERS",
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
    "write_loc",
    "write_ph2dt_inp",
    "write_phase",
    "write_reloc",
    "write_res",
    "write_sta",
    "write_stations",
]
