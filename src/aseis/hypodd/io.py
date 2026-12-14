"""
Reading and writing the HypoDD files (User Guide to HypoDD Version 2.1b,
Waldhauser, 06/2012, extending USGS Open-File Report 01-113):
station.dat, phase.dat, event.dat, dt.ct, dt.cc, ph2dt.inp, hypoDD.inp
and the outputs hypoDD.reloc (and .loc), hypoDD.res and hypoDD.sta.

Tables are pandas DataFrames with times in s since 1970 (UTC), depths in
km as written in the files, elevations in m and phases as "P" or "S".
Differential time tables refer to events by id and to stations by code.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from aseis._aseis import hypodd as _hypodd

PathLike = str | os.PathLike


def _read(path: PathLike) -> str:
    return Path(path).read_text()


def _write(path: PathLike, text: str) -> None:
    Path(path).write_text(text)


def _text(values) -> pd.api.extensions.ExtensionArray:
    """A binding's text column (pyarrow large_string) as a pandas ``str``
    array, without a copy."""
    return pd.array(values, dtype="str")


def _phase_labels(codes: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(codes) == 1, "S", "P")


def _phase_codes(labels) -> np.ndarray:
    upper = pd.Series(labels, dtype=str).str.upper().to_numpy()
    if not np.isin(upper, ["P", "S"]).all():
        raise ValueError("phases must be 'P' or 'S'")
    return (upper == "S").astype(np.int64)


def _columns(frame: pd.DataFrame, names: dict[str, type]) -> dict[str, np.ndarray]:
    missing = [n for n in names if n not in frame.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    return {n: np.ascontiguousarray(frame[n].to_numpy(t)) for n, t in names.items()}


EVENT_FLOATS = (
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
    for k in EVENT_FLOATS[4:]:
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


def read_stations(path: PathLike) -> pd.DataFrame:
    """Read station.dat: columns code, latitude, longitude, elevation (m)."""
    d = _hypodd.parse_stations(_read(path))
    d["code"] = _text(d["code"])
    return pd.DataFrame(
        {k: d[k] for k in ("code", "latitude", "longitude", "elevation")}
    )


def write_stations(path: PathLike, stations: pd.DataFrame) -> None:
    """Write station.dat from columns code, latitude, longitude, elevation."""
    codes, cols = _station_columns(stations)
    _write(path, _hypodd.format_stations(codes, cols))


def read_events(path: PathLike) -> pd.DataFrame:
    """Read event.dat: columns id, time, latitude, longitude, depth (km),
    magnitude, horizontal_error, depth_error (km) and rms (s)."""
    d = _hypodd.parse_events(_read(path))
    return pd.DataFrame({k: d[k] for k in ("id", *EVENT_FLOATS)})


def write_events(path: PathLike, events: pd.DataFrame) -> None:
    """Write event.dat from the columns of :func:`read_events` (the last
    four optional)."""
    _write(path, _hypodd.format_events(_event_columns(events)))


def read_phase(
    path: PathLike, stations: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read phase.dat. Returns the events (as :func:`read_events`) and the
    picks (columns event_id, station (code), time (travel time, s), weight
    and phase). Picks at stations not in ``stations`` (a table of
    :func:`read_stations`) are dropped.
    """
    codes = [str(c) for c in stations["code"]]
    d = _hypodd.parse_phase(_read(path), codes)
    e, p = d["events"], d["picks"]
    events = pd.DataFrame({k: e[k] for k in ("id", *EVENT_FLOATS)})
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


def write_phase(path: PathLike, events: pd.DataFrame, picks: pd.DataFrame) -> None:
    """Write phase.dat from events (as :func:`read_events`) and picks (as
    :func:`read_phase`)."""
    ev = _event_columns(events)
    row = {int(i): k for k, i in enumerate(ev["id"])}
    codes = sorted(set(picks["station"].astype(str)))
    code_row = {c: k for k, c in enumerate(codes)}
    try:
        event = np.array([row[int(i)] for i in picks["event_id"]], dtype=np.int64)
    except KeyError as e:
        raise ValueError(f"pick of unknown event id {e.args[0]}") from None
    cols = {
        "event": event,
        "station": np.array(
            [code_row[str(c)] for c in picks["station"]], dtype=np.int64
        ),
        "time": picks["time"].to_numpy(np.float64),
        "weight": picks["weight"].to_numpy(np.float64),
        "phase": _phase_codes(picks["phase"]),
    }
    _write(path, _hypodd.format_phase(ev, cols, codes))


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
    path: PathLike, events: pd.DataFrame, stations: pd.DataFrame
) -> pd.DataFrame:
    """
    Read dt.ct: columns id_1, id_2, station (code), travel_time_1,
    travel_time_2 (s), weight, phase. Rows of events or stations not in
    ``events`` or ``stations`` (tables of :func:`read_events` and
    :func:`read_stations`) are dropped.
    """
    ids = np.ascontiguousarray(events["id"].to_numpy(np.int64))
    codes = [str(c) for c in stations["code"]]
    return _dt_frame(_hypodd.parse_dt_ct(_read(path), ids, codes), ids, codes, "ct")


def read_dt_cc(
    path: PathLike, events: pd.DataFrame, stations: pd.DataFrame
) -> pd.DataFrame:
    """
    Read dt.cc: columns id_1, id_2, station, dt (s), weight, phase,
    origin_time_correction (s; NaN for unknown, written as -999), as
    :func:`read_dt_ct`.
    """
    ids = np.ascontiguousarray(events["id"].to_numpy(np.int64))
    codes = [str(c) for c in stations["code"]]
    return _dt_frame(_hypodd.parse_dt_cc(_read(path), ids, codes), ids, codes, "cc")


def _dt_columns(dt: pd.DataFrame, floats: tuple[str, ...]):
    ids = np.unique(
        np.concatenate([dt["id_1"].to_numpy(np.int64), dt["id_2"].to_numpy(np.int64)])
    )
    codes = sorted(set(dt["station"].astype(str)))
    code_row = {c: k for k, c in enumerate(codes)}
    cols = {
        "event_1": np.searchsorted(ids, dt["id_1"].to_numpy(np.int64)).astype(np.int64),
        "event_2": np.searchsorted(ids, dt["id_2"].to_numpy(np.int64)).astype(np.int64),
        "station": np.array([code_row[str(c)] for c in dt["station"]], dtype=np.int64),
        "phase": _phase_codes(dt["phase"]),
    }
    for k in floats:
        if k in dt.columns:
            cols[k] = np.ascontiguousarray(dt[k].to_numpy(np.float64))
    return cols, np.ascontiguousarray(ids), codes


def write_dt_ct(path: PathLike, dt: pd.DataFrame) -> None:
    """Write dt.ct from the columns of :func:`read_dt_ct`."""
    cols, ids, codes = _dt_columns(dt, ("travel_time_1", "travel_time_2", "weight"))
    _write(path, _hypodd.format_dt_ct(cols, ids, codes))


def write_dt_cc(path: PathLike, dt: pd.DataFrame) -> None:
    """Write dt.cc from the columns of :func:`read_dt_cc`
    (origin_time_correction optional, 0 when missing)."""
    cols, ids, codes = _dt_columns(dt, ("dt", "weight", "origin_time_correction"))
    _write(path, _hypodd.format_dt_cc(cols, ids, codes))


def read_ph2dt_inp(path: PathLike) -> dict:
    """Read ph2dt.inp: station_file, phase_file and the parameters of
    :func:`aseis.hypodd.ph2dt`."""
    return dict(_hypodd.parse_ph2dt_inp(_read(path)))


def write_ph2dt_inp(
    path: PathLike, station_file: str, phase_file: str, **params
) -> None:
    """Write ph2dt.inp; ``params`` are those of :func:`aseis.hypodd.ph2dt`
    (``None`` or missing for the defaults)."""
    _write(path, _hypodd.format_ph2dt_inp(station_file, phase_file, **params))


def read_hypodd_inp(path: PathLike) -> dict:
    """
    Read hypoDD.inp (version 2): ``files`` (dict of file names by key:
    dt_cc, dt_ct, events, stations, loc, reloc, sta, res, src; None when
    not given), ``data`` ("cc", "ct" or "both"), ``model_top`` (km),
    ``model_vp``, ``model_vs`` (km/s) and the parameters of
    :func:`aseis.hypodd.relocate_arrays`.
    """
    return dict(_hypodd.parse_hypodd_inp(_read(path)))


def write_hypodd_inp(
    path: PathLike, files: dict, model_top, model_vp, model_vs, *, data: str, **params
) -> None:
    """Write hypoDD.inp (version 2) from the content of
    :func:`read_hypodd_inp`."""
    if params.get("iterations") is not None:
        params["iterations"] = np.asarray(params["iterations"], dtype=np.float64)
    if params.get("event_ids") is not None:
        params["event_ids"] = np.asarray(params["event_ids"], dtype=np.int64)
    _write(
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


RELOC_COLUMNS = (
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


def read_reloc(path: PathLike) -> pd.DataFrame:
    """Read hypoDD.reloc or hypoDD.loc: columns id, latitude, longitude,
    depth (km), x, y, z (m from the cluster centroid), x_error, y_error,
    z_error (m), time (s since 1970), magnitude, the numbers of
    differential times used, rms_cc and rms_ct (s; -9 for none, NaN in
    .loc) and cluster."""
    d = _hypodd.parse_reloc(_read(path))
    return pd.DataFrame({k: d[k] for k in RELOC_COLUMNS})


def read_res(path: PathLike) -> pd.DataFrame:
    """Read hypoDD.res: columns station, dt, id_1, id_2, kind (1 cc P, 2 cc
    S, 3 ct P, 4 ct S), weight_apriori, residual (s), weight, separation
    (km)."""
    d = _hypodd.parse_res(_read(path))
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


def read_sta(path: PathLike) -> pd.DataFrame:
    """Read hypoDD.sta: columns station, latitude, longitude, the numbers
    of differential times, rms_cc, rms_ct (s) and cluster."""
    d = _hypodd.parse_sta(_read(path))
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


def write_reloc(path: PathLike, results: dict, events: dict) -> None:
    """Write hypoDD.reloc from ``relocate_arrays(...)["events"]`` and the
    ``events`` given to it."""
    _write(path, _hypodd.format_reloc(results, events))


def write_loc(path: PathLike, results: dict, events: dict) -> None:
    """Write hypoDD.loc (initial locations) like :func:`write_reloc`."""
    _write(path, _hypodd.format_loc(results, events))


def write_res(path: PathLike, residuals: dict, ids, codes) -> None:
    """Write hypoDD.res from ``relocate_arrays(...)["residuals"]``, the
    event ids and the station codes of the input rows."""
    _write(
        path,
        _hypodd.format_res(
            residuals, np.asarray(ids, dtype=np.int64), [str(c) for c in codes]
        ),
    )


def write_sta(path: PathLike, residuals: dict, codes, stations: dict) -> None:
    """Write hypoDD.sta from ``relocate_arrays(...)["stations"]``, the
    station codes and the ``stations`` given to it."""
    _write(path, _hypodd.format_sta(residuals, [str(c) for c in codes], stations))
