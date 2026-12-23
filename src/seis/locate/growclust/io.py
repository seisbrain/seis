"""
Readers of GrowClust's input and output files.

GrowClust's control file names an event list (``fin_evlist``), a station
list (``fin_stlist``), differential times (``fin_xcordat``, text format) and
a velocity model (``fin_vzmdl``, read by `seis.io.read_velocity_model()`
with ``file_format="growclust.vzmodel"``). `read_evlist_inputs()`,
`read_stlist_inputs()` and `read_xcordat_inputs()` read the first three
as the catalog, stations and ``differential_times`` of
`seis.locate.growclust.relocate()`, given the format codes of the control
file (``evlist_fmt``, ``stlist_fmt``, ``tdif_fmt``). `read_catalog()` and
`read_clusters()` read the relocated catalog (``fout_cat``) and cluster
file (``fout_clust``) of a run as written (raw), depths in m below sea
level. Each reader takes a ``path`` (a path, ``bytes`` or a file
object, compressed or not) or ``text=``. The files are parsed by the Rust
crate's readers, the ones its control-file driver uses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa

from seis._seis import growclust as _growclust
from seis.core import _warn
from seis.core import tables as T
from seis.core.select import PHASE_CODES
from seis.io._source import open_source
from seis.warnings import DataSkippedWarning


def _times(seconds: np.ndarray) -> np.ndarray:
    """Seconds since 1970 as datetime64[us] (years 0 to 9999 fit)."""
    return np.round(np.asarray(seconds) * 1e6).astype(np.int64).view("datetime64[us]")


def read_evlist_inputs(
    path=None, *, text: str | None = None, fmt: int
) -> T.EventTables:
    """
    Read a GrowClust event list (``fin_evlist``) as the catalog of
    `seis.locate.growclust.relocate()`.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The event list: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.
    fmt : int
        What a line holds, the control file's ``evlist_fmt``:

        - 0: an event of an "evlist", in fixed columns.
        - 1: the event line of a phase file: year, month, day, hour, minute,
          second, latitude, longitude, depth (km), magnitude, three errors
          and the event's id.
        - 2: an event of GrowClust's own catalog (``out.growclust_cat``): the
          time, the id, latitude, longitude, depth and magnitude.
        - 3: an event as Hypoinverse lists it: the id, the time, latitude,
          longitude, depth, three errors and the magnitude.

    Returns
    -------
    seis.core.tables.EventTables
        The events (``event_id`` is the file's id as text), each with an origin
        (depth in m below sea level, as in the file) and a magnitude.

    Raises
    ------
    ValueError
        For both or neither of ``path`` and ``text``, an unknown format or
        a line that cannot be read (the message names the line).
    """
    src = open_source(path, text=text)
    d = _growclust.parse_event_list(src.text(), fmt, src.name)
    events = pd.DataFrame(
        {
            "event_id": pd.array(d["id"].astype(str), dtype="str"),
            "time": _times(d["time"]),
            "latitude": d["latitude"],
            "longitude": d["longitude"],
            "depth": d["depth"],
            "magnitude": d["magnitude"],
        }
    )
    return T.to_tables({"events": events})


def read_stlist_inputs(path=None, *, text: str | None = None, fmt: int) -> pd.DataFrame:
    """
    Read a GrowClust station list (``fin_stlist``) as the stations of
    `seis.locate.growclust.relocate()`.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The station list: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.
    fmt : int
        What a line holds, the control file's ``stlist_fmt``:

        - 0: a channel of a SEED station list, in fixed columns.
        - 1: the station, latitude and longitude, after a network code or
          without one.
        - 2: the same, and the elevation (m).

    Returns
    -------
    pandas.DataFrame
        One row per station (the first of a repeated name), a station table
        for `seis.locate.growclust.relocate()`: ``network`` (empty, as
        GrowClust matches stations by name alone), ``station``,
        ``latitude``, ``longitude`` and ``elevation`` (m; 0 for formats 0
        and 1, which have none).

    Raises
    ------
    ValueError
        For both or neither of ``path`` and ``text``, an unknown format or
        a line that cannot be read.
    """
    src = open_source(path, text=text)
    d = _growclust.parse_station_list(src.text(), fmt, src.name)
    station = pd.array(d["station"], dtype="str")
    return pd.DataFrame(
        {
            "network": pd.array([""] * len(station), dtype="str"),
            "station": station,
            "latitude": d["latitude"],
            "longitude": d["longitude"],
            "elevation": d["elevation"],
        }
    )


def read_xcordat_inputs(
    path=None, *, text: str | None = None, tdif_fmt: int
) -> pd.DataFrame:
    """
    Read GrowClust differential times (``fin_xcordat``, text format) as the
    ``differential_times`` of `seis.locate.growclust.relocate()`.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The differential time file, ``# id1 id2 [otc]`` pair lines, each
        followed by ``sta dt rxcor phase`` lines: a path, its contents, or
        a binary or text file object (compressed or not).
    text : str, optional
        Its text, instead of ``path``.
    tdif_fmt : int
        The sign of its times, the control file's ``tdif_fmt``: 12 where they
        are travel time 1 minus travel time 2, 21 where they are travel time 2
        minus travel time 1.

    Returns
    -------
    pandas.DataFrame
        One row per observation, the differential time table of the
        [io guide](../user-guide/io.qmd#differential-times):
        ``event_id_1``, ``event_id_2`` (ids as text, as
        `read_evlist_inputs()` gives them), ``network`` (empty, as
        `read_stlist_inputs()` gives it),
        ``station``, ``location`` and ``channel`` (empty), ``phase`` ("P"
        or "S"; a phase other than S is P, as in the original), ``dt``
        (travel time 1 minus travel time 2, s), ``weight`` (``cc**2``, the
        weight of `seis.waveform.correlation_differential_times()`; GrowClust
        does not read it), ``cc`` (the file's rxcor), ``kind`` ("cc") and
        ``origin_time_correction`` (s, the pair line's OTC, 0 where it has
        none; negated with ``tdif_fmt`` 21, so that ``dt -
        origin_time_correction`` is the corrected travel time 1 minus
        travel time 2). The original GrowClust reads and ignores the OTC;
        seis's relocators subtract it, as HypoDD does with dt.cc.

    Warns
    -----
    DataSkippedWarning
        For observations of an unknown origin time correction (OTC -999,
        as in HypoDD's dt.cc), left out as HypoDD leaves them out.

    Raises
    ------
    ValueError
        For both or neither of ``path`` and ``text``, a ``tdif_fmt`` other
        than 12 or 21, or a line that cannot be read.
    """
    if tdif_fmt not in (12, 21):
        raise ValueError(f"tdif_fmt: must be 12 or 21, got {tdif_fmt!r}")
    src = open_source(path, text=text)
    d = _growclust.parse_xcor(src.text(), src.name)
    unknown = d["otc"] == -999.0
    if unknown.any():
        _warn.warn(
            DataSkippedWarning,
            f"{int(unknown.sum())} differential time(s) of an unknown origin time "
            "correction (-999) left out",
        )
        keep = ~unknown
        d = {
            k: v[keep] if isinstance(v, np.ndarray) else v.filter(pa.array(keep))
            for k, v in d.items()
        }
    n = len(d["dt"])
    empty = pd.array([""] * n, dtype="str")
    is_s = d["phase"] == PHASE_CODES["S"]
    sign = 1.0 if tdif_fmt == 12 else -1.0
    return pd.DataFrame(
        {
            "event_id_1": pd.array(d["id1"].astype(str), dtype="str"),
            "event_id_2": pd.array(d["id2"].astype(str), dtype="str"),
            "network": empty,
            "station": pd.array(d["station"], dtype="str"),
            "location": empty,
            "channel": empty,
            "phase": pd.array(np.where(is_s, "S", "P"), dtype="str"),
            "dt": sign * d["dt"],
            "weight": d["rxcor"] ** 2,
            "kind": pd.array(["cc"] * n, dtype="str"),
            "cc": d["rxcor"],
            "origin_time_correction": sign * d["otc"],
        }
    )


def _mad(values: np.ndarray) -> np.ndarray:
    """A MAD column (m), NaN for GrowClust's -1 km (no bootstrap)."""
    return np.where(values < 0.0, np.nan, values)


def read_catalog(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read a GrowClust relocated catalog (``fout_cat``, e.g.
    ``out.growclust_cat``) as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The catalog file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        One row per event of the run's event list, in file order: ``event_id``
        (text), ``time`` (relocated origin time,
        datetime64[us]), ``latitude``, ``longitude``, ``depth`` (m below sea
        level), ``magnitude``, ``event_number`` (GrowClust's 1-based serial
        number), ``cluster``, ``cluster_size`` (the file's ``nbranch``; 1
        for an event left alone), ``relocated`` (``cluster_size`` > 1),
        ``n_pairs``, ``n_dt_p``, ``n_dt_s`` (the event's pairs and P and S
        differential times in its cluster's residuals), ``rms_p`` and
        ``rms_s`` (s; GrowClust writes 0 where there are none),
        ``horizontal_uncertainty`` and ``depth_uncertainty`` (m) and
        ``time_uncertainty`` (s), the bootstrap MADs (NaN where GrowClust
        writes -1, without bootstrap), and ``catalog_latitude``,
        ``catalog_longitude`` and ``catalog_depth`` (m), the input location.

    Raises
    ------
    ValueError
        For both or neither of ``path`` and ``text``, or a line that cannot
        be read (the message names the line).

    Notes
    -----
    `read_evlist_inputs()` with ``fmt=2`` reads the same file as an event
    list (the starting locations of a new run).
    """
    src = open_source(path, text=text)
    d = _growclust.parse_catalog(src.text(), src.name)
    size = d["cluster_size"]
    return pd.DataFrame(
        {
            "event_id": pd.array(d["id"].astype(str), dtype="str"),
            "time": _times(d["time"]),
            "latitude": d["latitude"],
            "longitude": d["longitude"],
            "depth": d["depth"],
            "magnitude": d["magnitude"],
            "event_number": d["qid"],
            "cluster": d["cluster"],
            "cluster_size": size,
            "relocated": size > 1,
            "n_pairs": d["n_pairs"],
            "n_dt_p": d["n_dt_p"],
            "n_dt_s": d["n_dt_s"],
            "rms_p": d["rms_p"],
            "rms_s": d["rms_s"],
            "horizontal_uncertainty": _mad(d["mad_h"]),
            "depth_uncertainty": _mad(d["mad_z"]),
            "time_uncertainty": _mad(d["mad_t"]),
            "catalog_latitude": d["latitude_cat"],
            "catalog_longitude": d["longitude_cat"],
            "catalog_depth": d["depth_cat"],
        }
    )


def read_clusters(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read a GrowClust cluster file (``fout_clust``, e.g.
    ``out.growclust_clust``) as written: its cluster headers and the
    locations of its event lines (each event's time, magnitude and errors
    are those of `read_catalog()`).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The cluster file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        One row per event line, in file order (the clusters of at least
        ``nbranch_min`` events): ``cluster``, ``cluster_size`` (its
        header's), ``event_id`` (text), ``event_number`` (1-based serial
        number), ``latitude``, ``longitude``, ``depth`` (m below sea
        level), ``x``, ``y`` and ``z`` (m east, north and down of the
        cluster's centroid), ``catalog_depth`` (m; GrowClust adds its
        datum here with station list format 2, the rewrite does not), and
        the centroid of its cluster, from the header:
        ``cluster_latitude``, ``cluster_longitude``, ``cluster_depth`` (m
        below sea level) and ``cluster_time_offset`` (s).

    Raises
    ------
    ValueError
        For both or neither of ``path`` and ``text``, a line that cannot be
        read, or a header not followed by as many event lines of its
        cluster as its size.
    """
    src = open_source(path, text=text)
    d = _growclust.parse_clusters(src.text(), src.name)
    heads, members = d["clusters"], d["members"]
    # (the parser checks that each header is followed by its events)
    sizes = heads["size"]
    head = np.repeat(np.arange(len(sizes)), sizes)
    return pd.DataFrame(
        {
            "cluster": members["cluster"],
            "cluster_size": sizes[head],
            "event_id": pd.array(members["id"].astype(str), dtype="str"),
            "event_number": members["qid"],
            "latitude": members["latitude"],
            "longitude": members["longitude"],
            "depth": members["depth"],
            "x": members["x"],
            "y": members["y"],
            "z": members["z"],
            "catalog_depth": members["depth_cat"],
            "cluster_latitude": heads["latitude"][head],
            "cluster_longitude": heads["longitude"][head],
            "cluster_depth": heads["depth"][head],
            "cluster_time_offset": heads["time_offset"][head],
        }
    )


__all__ = [
    "read_catalog",
    "read_clusters",
    "read_evlist_inputs",
    "read_stlist_inputs",
    "read_xcordat_inputs",
]
