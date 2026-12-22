"""
Readers and writers of REAL's files.

REAL's inputs are a station list (``station.dat``: longitude, latitude,
network, station, channel and elevation in km), one pick file per station
and phase (``<NET>.<STA>.P.txt`` and ``.S.txt`` in a directory: time in s
after midnight of the day of ``-D``, weight and amplitude) and, for
layered models, a travel-time table (``ttdb.txt``). `read_stations()`,
`read_picks()` and `read_travel_time_table()` read them as the inputs of
`seis.associate.real.associate()` (SI units; times as ``datetime64``),
and `write_stations()`, `write_picks()` and `write_travel_time_table()`
write them for REAL. Its outputs, `catalog_sel.txt`, `phase_sel.txt`,
`hypolocSA.dat` and `hypophase.dat`, are read by `read_catalog_sel()`,
`read_phase_sel()`, `read_hypoloc_sa()` and `read_hypophase()`
(depths in m, times as ``datetime64``; REAL's other values as written). Each
reader takes a ``path`` (a path, ``bytes`` or a file object, compressed or
not) or ``text=``; the files are parsed by the Rust crate's parsers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from seis._seis import real as _real
from seis.associate.real.core import (
    _M_PER_DEGREE,
    _TABLE_DIMS,
    _TABLE_PHASES,
    _table_columns,
)
from seis.core._checks import require_columns
from seis.core.select import phase_kind, rejected
from seis.core.times import to_datetime64
from seis.io._source import creating_directory, open_source, write_text

#: m per km.
_M_PER_KM = 1000.0


def _text(path, text) -> str:
    return open_source(path, text=text).text()


def _str(values) -> pd.Series:
    return pd.Series(pd.array(np.asarray(values).astype(str), dtype="str"))


def _day(date) -> np.datetime64:
    """Midnight (ns) of the day of ``date`` (a ``datetime64``, a date
    string or anything `seis.core.times.to_datetime64()` takes)."""
    ns = to_datetime64(np.atleast_1d(np.asarray(date, dtype=object)))[0]
    if np.isnat(ns):
        raise ValueError(f"date {date!r} is not a date")
    return ns.astype("datetime64[D]").astype("datetime64[ns]")


def _datetimes(d: dict) -> np.ndarray:
    """``datetime64[ns]`` of the year, month, day, hour, minute and second
    columns of ``d`` (a day past the month's end, as REAL may write,
    counts on)."""
    months = (d["year"] - 1970) * 12 + (d["month"] - 1)
    days = months.astype("datetime64[M]").astype("datetime64[D]") + (d["day"] - 1)
    seconds = d["hour"] * 3600 + d["minute"] * 60 + d["second"]
    return days.astype("datetime64[ns]") + np.round(seconds * 1e9).astype(
        "timedelta64[ns]"
    )


def read_stations(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read REAL's station list.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The station list (``station.dat``): a path, its contents, or a
        file object (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        One row per station: network, station, channel, latitude,
        longitude (degrees) and elevation (m).

    Raises
    ------
    ValueError
        If the list cannot be read (the message names the station).
    """
    d = _real.parse_stations(_text(path, text))
    return pd.DataFrame(
        {
            "network": pd.array(d["network"], dtype="str"),
            "station": pd.array(d["station"], dtype="str"),
            "channel": pd.array(d["channel"], dtype="str"),
            "latitude": d["latitude"],
            "longitude": d["longitude"],
            "elevation": d["elevation"] * _M_PER_KM,
        }
    )


def write_stations(stations: pd.DataFrame, path) -> None:
    """
    Write a station list for REAL.

    Parameters
    ----------
    stations : pandas.DataFrame
        Columns network, station, latitude, longitude (degrees) and
        elevation (m), and optionally channel (default ``"HHZ"``).
    path : str, os.PathLike or binary file object
        Where to write.

    Raises
    ------
    ValueError
        If a column is missing, or a code is empty or holds whitespace.
    """
    require_columns(
        stations,
        ("network", "station", "latitude", "longitude", "elevation"),
        "stations",
    )
    channel = (
        stations["channel"]
        if "channel" in stations.columns
        else ["HHZ"] * len(stations)
    )
    lines = []
    for net, sta, cha, lat, lon, elev in zip(
        stations["network"],
        stations["station"],
        channel,
        stations["latitude"],
        stations["longitude"],
        stations["elevation"],
        strict=True,
    ):
        for code in (net, sta, cha):
            _check_code(code)
        lines.append(
            f"{float(lon)!r} {float(lat)!r} {net} {sta} {cha} {elev / _M_PER_KM!r}\n"
        )
    write_text(path, "".join(lines))


def _check_code(code) -> None:
    """``ValueError`` unless ``code`` can be one of REAL's codes, and a part
    of its pick file names: a non-empty word without path separators."""
    text = str(code)
    if (
        not text
        or text in (".", "..")
        or any(c.isspace() or c in "/\\\0" for c in text)
    ):
        raise ValueError(
            "REAL's codes must be non-empty words without path separators, "
            f"got {code!r}"
        )


def read_picks(directory, stations: pd.DataFrame, *, date) -> pd.DataFrame:
    """
    Read REAL's pick files of the stations of a station list.

    Parameters
    ----------
    directory : str or os.PathLike
        The directory of pick files (``<NET>.<STA>.P.txt`` and
        ``<NET>.<STA>.S.txt``; a missing file has no picks).
    stations : pandas.DataFrame
        The stations (`read_stations()`): columns network and station.
    date : str, datetime64 or UTCDateTime
        The day of the picks (REAL's ``-D``): pick times are seconds after
        its midnight (UTC).

    Returns
    -------
    pandas.DataFrame
        A pick table: network, station, location and channel (empty),
        phase_hint (``"P"`` or ``"S"``), time (``datetime64[ns]``, UTC),
        probability (REAL's pick weight) and amplitude, by station and
        phase in file order.

    Raises
    ------
    ValueError
        If a pick file cannot be read.
    """
    require_columns(stations, ("network", "station"), "stations")
    day = _day(date)
    frames = []
    for net, sta in zip(stations["network"], stations["station"], strict=True):
        for phase in ("P", "S"):
            path = Path(directory) / f"{net}.{sta}.{phase}.txt"
            if not path.is_file():
                continue
            d = _real.parse_picks(path.read_text())
            n = len(d["time"])
            frames.append(
                pd.DataFrame(
                    {
                        "network": [str(net)] * n,
                        "station": [str(sta)] * n,
                        "location": [""] * n,
                        "channel": [""] * n,
                        "phase_hint": [phase] * n,
                        "time": day
                        + np.round(d["time"] * 1e9).astype("timedelta64[ns]"),
                        "probability": d["weight"],
                        "amplitude": d["amplitude"],
                    }
                )
            )
    columns = ["network", "station", "location", "channel", "phase_hint", "time"]
    if not frames:
        out = pd.DataFrame({c: pd.Series(dtype="str") for c in columns})
        out["time"] = pd.Series(dtype="datetime64[ns]")
        return out.assign(
            probability=pd.Series(dtype=float), amplitude=pd.Series(dtype=float)
        )
    out = pd.concat(frames, ignore_index=True)
    for c in columns[:5]:
        out[c] = out[c].astype("str")
    return out


def write_picks(picks: pd.DataFrame, directory, *, date) -> None:
    """
    Write a pick table as REAL's pick files.

    Parameters
    ----------
    picks : pandas.DataFrame
        Columns network, station, phase_hint and time, and optionally
        probability (written as REAL's pick weight; default 1) and
        amplitude (default 0). P and S first arrivals are written
        (`seis.core.select.phase_kind()`); other picks are left out, and
        rejected ones (``evaluation_status``).
    directory : str or os.PathLike
        The directory of the files ``<NET>.<STA>.P.txt`` and
        ``<NET>.<STA>.S.txt``, written whole: it must not exist, and
        appears only complete.
    date : str, datetime64 or UTCDateTime
        The day of REAL's ``-D``: times are written as seconds after its
        midnight (UTC).

    Raises
    ------
    ValueError
        If a column is missing, or a network or station code is not a
        non-empty word without path separators.
    FileExistsError
        If ``directory`` exists.
    """
    require_columns(picks, ("network", "station", "phase_hint", "time"), "picks")
    day = _day(date)
    kind = phase_kind(picks["phase_hint"])
    seconds = (to_datetime64(picks["time"]) - day) / np.timedelta64(1, "s")
    weight = picks["probability"] if "probability" in picks.columns else 1.0
    amp = picks["amplitude"] if "amplitude" in picks.columns else 0.0
    rows = pd.DataFrame(
        {
            "net": picks["network"].astype(str).to_numpy(),
            "sta": picks["station"].astype(str).to_numpy(),
            "kind": kind,
            "t": np.asarray(seconds, dtype=float),
            "w": np.broadcast_to(np.asarray(weight, dtype=float), len(picks)),
            "a": np.broadcast_to(np.asarray(amp, dtype=float), len(picks)),
        }
    )
    rows = rows[(rows["kind"] != "") & np.isfinite(rows["t"]) & ~rejected(picks)]
    for code in pd.unique(np.concatenate([rows["net"], rows["sta"]])):
        _check_code(code)
    with creating_directory(Path(directory)) as out:
        out.mkdir()
        for (net, sta, k), g in rows.groupby(["net", "sta", "kind"], sort=True):
            text = "".join(
                f"{t!r} {w!r} {a!r}\n"
                for t, w, a in zip(g["t"], g["w"], g["a"], strict=True)
            )
            (out / f"{net}.{sta}.{k}.txt").write_text(text)


def _table_dataset(d: dict) -> xr.Dataset:
    """The Dataset (SI) of REAL's table columns ``d``; ``ValueError`` if
    its rows are not a grid."""
    distance, depth = d["distance"], d["depth"]
    nx = int(np.count_nonzero(depth == depth[0])) if len(depth) else 0
    if nx == 0 or len(depth) % nx:
        raise ValueError("the travel-time table is not a grid of depths by distances")
    nz = len(depth) // nx
    grid_x = distance[:nx]
    grid_z = depth[::nx]
    if not (
        (distance.reshape(nz, nx) == grid_x).all()
        and (depth.reshape(nz, nx) == grid_z[:, None]).all()
        and (np.diff(grid_x) > 0).all()
        and (np.diff(grid_z) > 0).all()
    ):
        raise ValueError(
            "the travel-time table is not a grid: give its rows depth by depth, each "
            "over the same increasing distances"
        )
    scale = {
        "time": 1.0,
        "ray_parameter": 1.0 / _M_PER_DEGREE,
        "vertical_slowness": 1.0 / _M_PER_KM,
    }

    def grid(column, dtype=float) -> np.ndarray:
        """The P and S columns ``column`` of the rows on the table's dims."""
        rows = [np.asarray(d[f"{p}_{column}"], dtype=dtype) for p in "ps"]
        return np.stack([r.reshape(nz, nx).T for r in rows])

    data = {v: (_TABLE_DIMS, grid(v) * f) for v, f in scale.items()}
    data["phase_name"] = (_TABLE_DIMS, grid("phase", str))
    return xr.Dataset(
        data,
        coords={
            "phase": list(_TABLE_PHASES),
            "distance": grid_x * _M_PER_DEGREE,
            "depth": grid_z * _M_PER_KM,
        },
    )


def read_travel_time_table(path=None, *, text: str | None = None) -> xr.Dataset:
    """
    Read REAL's travel-time table.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The table (``ttdb.txt``): rows of distance (degrees), depth (km),
        P and S times (s), ray parameters (s/degree), vertical slownesses
        (s/km) and phase names, depth by depth over the same distances.
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    xarray.Dataset
        The table of `seis.associate.real.travel_time_table()`: ``time``,
        ``ray_parameter``, ``vertical_slowness`` and the file's phase names
        ``phase_name``, in SI units on the dims (phase, distance, depth),
        distances and depths in m (at REAL's 111.19 km a degree).

    Raises
    ------
    ValueError
        If the table cannot be read or its rows are not a grid.
    """
    return _table_dataset(_real.parse_table(_text(path, text)))


def write_travel_time_table(table: xr.Dataset, path) -> None:
    """
    Write a travel-time table in REAL's format.

    Parameters
    ----------
    table : xarray.Dataset
        A table of `seis.associate.real.travel_time_table()` or
        ``seis.taup.travel_time_table()`` (SI units, phases ``"P"`` and
        ``"S"``); phase names ``phase_name`` default to ``"P"`` and
        ``"S"``.
    path : str, os.PathLike or binary file object
        Where to write.

    Raises
    ------
    ValueError
        If ``table`` is not a travel-time table, or has a node without an
        arrival (NaN), which REAL's format cannot hold.
    """
    # REAL's units: degrees, km, s, s/degree and s/km
    factors = (1 / _M_PER_DEGREE, 1 / _M_PER_KM, 1, 1) + (_M_PER_DEGREE,) * 2
    factors += (_M_PER_KM,) * 2
    cols = _table_columns(table, complete=True)
    cols = [c * f for c, f in zip(cols, factors, strict=True)]
    n = len(cols[0])
    if "phase_name" in table:
        named = table["phase_name"].broadcast_like(table["time"]).astype(str)
        names = [
            named.sel(phase=p).transpose("depth", "distance").to_numpy().ravel()
            for p in _TABLE_PHASES
        ]
    else:
        names = [np.full(n, p) for p in _TABLE_PHASES]
    lines = [
        " ".join(repr(float(c[i])) for c in cols) + f" {names[0][i]} {names[1][i]}\n"
        for i in range(n)
    ]
    write_text(path, "".join(lines))


def _catalog_frame(d: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "number": d["number"],
            "time": _datetimes(d),
            "latitude": d["latitude"],
            "longitude": d["longitude"],
            "depth": d["depth"] * _M_PER_KM,
            "std": d["std"],
            "magnitude": d["magnitude"],
            "magnitude_std": d["magnitude_std"],
            "n_p": d["n_p"],
            "n_s": d["n_s"],
            "n_picks": d["n_picks"],
            "n_p_and_s": d["n_p_and_s"],
            "gap": d["gap"],
        }
    )


def read_catalog_sel(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read REAL's ``catalog_sel.txt`` (the events at their grid nodes).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a file object.
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        One row per event: number, time (``datetime64[ns]``), latitude,
        longitude, depth (m), std (s), magnitude and magnitude_std (as
        REAL writes them; NaN from `seis.associate.real.compat`), n_p, n_s, n_picks,
        n_p_and_s and gap (degrees).

    Raises
    ------
    ValueError
        If a line cannot be read (the message names it).
    """
    return _catalog_frame(_real.parse_catalog(_text(path, text)))


def read_phase_sel(
    path=None, *, text: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read REAL's ``phase_sel.txt`` (the events and their picks).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a file object.
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    events : pandas.DataFrame
        The events, as `read_catalog_sel()` reads them.
    picks : pandas.DataFrame
        One row per pick: event_idx (the row of ``events``), network,
        station, phase, time (``datetime64[ns]``), travel_time (s after
        the origin), amplitude, residual (s), weight and backazimuth
        (degrees, from the station to the event).

    Raises
    ------
    ValueError
        If a line cannot be read (the message names it).
    """
    d = _real.parse_phase_sel(_text(path, text))
    events = _catalog_frame(d)
    ev = d["pick_event"]
    # the picks' times are seconds after midnight of REAL's -D
    day = events["time"].to_numpy() - np.round(d["time"] * 1e9).astype(
        "timedelta64[ns]"
    )
    picks = pd.DataFrame(
        {
            "event_idx": ev,
            "network": _str(d["pick_network"]),
            "station": _str(d["pick_station"]),
            "phase": _str(d["pick_phase"]),
            "time": day[ev] + np.round(d["pick_time"] * 1e9).astype("timedelta64[ns]"),
            "travel_time": d["pick_travel_time"],
            "amplitude": d["pick_amplitude"],
            "residual": d["pick_residual"],
            "weight": d["pick_weight"],
            "backazimuth": d["pick_backazimuth"],
        }
    )
    return events, picks


def _hypo_frame(d: dict, full: bool) -> pd.DataFrame:
    frame = {
        "number": d["number"],
        "time": _datetimes(d),
        "latitude": d["latitude"],
        "longitude": d["longitude"],
        "depth": d["depth"] * _M_PER_KM,
        "magnitude": d["magnitude"],
    }
    if full:
        frame |= {"n_picks": d["n_picks"], "gap": d["gap"], "rms": d["rms"]}
    return pd.DataFrame(frame)


def read_hypoloc_sa(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read REAL's ``hypolocSA.dat`` (the events at their refined locations).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a file object.
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        One row per event: number, time (``datetime64[ns]``), latitude,
        longitude, depth (m), magnitude, n_picks, gap (degrees) and rms
        (s).

    Raises
    ------
    ValueError
        If a line cannot be read (the message names it).
    """
    return _hypo_frame(_real.parse_hypoloc(_text(path, text)), True)


def read_hypophase(
    path=None, *, text: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read REAL's ``hypophase.dat`` (the refined events and their picks, the
    input of HypoDD's ph2dt).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a file object.
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    events : pandas.DataFrame
        One row per event: number, time (``datetime64[ns]``), latitude,
        longitude, depth (m) and magnitude.
    picks : pandas.DataFrame
        One row per pick: event_idx (the row of ``events``), station,
        phase, travel_time (s after the origin) and time
        (``datetime64[ns]``).

    Raises
    ------
    ValueError
        If a line cannot be read (the message names it).
    """
    d = _real.parse_hypophase(_text(path, text))
    events = _hypo_frame(d, False)
    ev = d["pick_event"]
    picks = pd.DataFrame(
        {
            "event_idx": ev,
            "station": _str(d["pick_station"]),
            "phase": _str(d["pick_phase"]),
            "travel_time": d["pick_travel_time"],
            "time": events["time"].to_numpy()[ev]
            + np.round(d["pick_travel_time"] * 1e9).astype("timedelta64[ns]"),
        }
    )
    return events, picks


__all__ = [
    "read_catalog_sel",
    "read_hypoloc_sa",
    "read_hypophase",
    "read_phase_sel",
    "read_picks",
    "read_stations",
    "read_travel_time_table",
    "write_picks",
    "write_stations",
    "write_travel_time_table",
]
