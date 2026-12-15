"""
Readers of GrowClust's input and output files.

GrowClust's control file names an event list (``fin_evlist``), a station
list (``fin_stlist``), differential times (``fin_xcordat``, text format) and
a velocity model (``fin_vzmdl``). The readers take the format codes the
control file gives (``evlist_fmt``, ``stlist_fmt``, ``tdif_fmt``) and
return the tables `aseis.growclust.relocate_tables()` accepts as they
are: depths in m below sea level in the events table, elevations in m,
differential times as travel time 1 minus travel time 2, and event ids as
text in both tables. `read_catalog()` and `read_clusters()` read
the relocated catalog (``fout_cat``) and cluster file (``fout_clust``) of a
run, with the result table's column names. The files are parsed by the
Rust crate's readers, the ones its control-file driver uses.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aseis._aseis import growclust as _growclust
from aseis.core.velocity import layered_model, layered_model_from_profile

PathLike = str | os.PathLike


def _text(path: PathLike) -> str:
    """The file's text, invalid UTF-8 replaced as the Rust driver reads it."""
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _times(seconds: np.ndarray) -> np.ndarray:
    """Seconds since 1970 as datetime64[us] (years 0 to 9999 fit)."""
    return np.round(np.asarray(seconds) * 1e6).astype(np.int64).view("datetime64[us]")


def read_events(path: PathLike, fmt: int) -> pd.DataFrame:
    """
    Read a GrowClust event list.

    Parameters
    ----------
    path : str or PathLike
        The event list file (``fin_evlist``).
    fmt : int
        Its format, the control file's ``evlist_fmt``: 0 = evlist, 1 =
        phase-file event lines, 2 = GrowClust catalog, 3 = HypoInverse-like.

    Returns
    -------
    pandas.DataFrame
        One row per event, the events table of
        `aseis.growclust.relocate_tables()`: ``event_id`` (the file's
        id as text), ``time`` (datetime64[us]), ``latitude``,
        ``longitude``, ``depth`` (m below sea level, as in the file) and
        ``magnitude``.

    Raises
    ------
    ValueError
        For an unknown format or a line that cannot be read (the message
        names the line).
    """
    d = _growclust.parse_event_list(_text(path), fmt, str(path))
    return pd.DataFrame(
        {
            "event_id": pd.array(d["id"].astype(str), dtype="str"),
            "time": _times(d["time"]),
            "latitude": d["latitude"],
            "longitude": d["longitude"],
            "depth": d["depth"] * 1000.0,
            "magnitude": d["magnitude"],
        }
    )


def read_stations(path: PathLike, fmt: int) -> pd.DataFrame:
    """
    Read a GrowClust station list.

    Parameters
    ----------
    path : str or PathLike
        The station list file (``fin_stlist``).
    fmt : int
        Its format, the control file's ``stlist_fmt``: 0 = SEED channel
        lines, 1 = ``[net] sta lat lon``, 2 = ``[net] sta lat lon elev``.

    Returns
    -------
    pandas.DataFrame
        One row per station (the first of a repeated name), a station table
        for `aseis.growclust.relocate_tables()`: ``network`` (empty, as
        GrowClust matches stations by name alone), ``station``,
        ``latitude``, ``longitude`` and ``elevation`` (m; 0 for formats 0
        and 1, which have none).

    Raises
    ------
    ValueError
        For an unknown format or a line that cannot be read.
    """
    d = _growclust.parse_station_list(_text(path), fmt, str(path))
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


def read_differential_times(path: PathLike, tdif_fmt: int) -> pd.DataFrame:
    """
    Read GrowClust differential times (``xcordata``, text format).

    Parameters
    ----------
    path : str or PathLike
        The differential time file (``fin_xcordat``): ``# id1 id2 [otc]``
        pair lines, each followed by ``sta dt rxcor phase`` lines.
    tdif_fmt : int
        Its sign convention, the control file's ``tdif_fmt``: 12 when ``dt``
        is travel time 1 minus travel time 2, 21 for the reverse.

    Returns
    -------
    pandas.DataFrame
        One row per observation, the differential times of
        `aseis.growclust.relocate_tables()`: ``event_id_1``,
        ``event_id_2`` (ids as text, as `read_events()` gives them),
        ``network`` (empty, as `read_stations()` gives it),
        ``station``, ``phase`` ("P" or "S"; a phase other than S is P, as in
        the original), ``dt`` (travel time 1 minus travel time 2, s), ``cc``
        (the file's rxcor) and ``kind`` ("cc").

    Raises
    ------
    ValueError
        For a ``tdif_fmt`` other than 12 or 21, or a line that cannot be
        read.
    """
    if tdif_fmt not in (12, 21):
        raise ValueError(f"tdif_fmt must be 12 or 21, got {tdif_fmt!r}")
    d = _growclust.parse_xcor(_text(path), str(path))
    n = len(d["dt"])
    return pd.DataFrame(
        {
            "event_id_1": pd.array(d["id1"].astype(str), dtype="str"),
            "event_id_2": pd.array(d["id2"].astype(str), dtype="str"),
            "network": pd.array([""] * n, dtype="str"),
            "station": pd.array(d["station"], dtype="str"),
            "phase": pd.array(np.where(d["phase"] == 2, "S", "P"), dtype="str"),
            "dt": d["dt"] if tdif_fmt == 12 else -d["dt"],
            "cc": d["rxcor"],
            "kind": pd.array(["cc"] * n, dtype="str"),
        }
    )


def _source(path: PathLike | None, text: str | None, name: str) -> tuple[str, str]:
    """The text to parse and the name of its file in error messages, from
    exactly one of ``path`` and ``text``."""
    if path is not None and text is None:
        return _text(path), str(path)
    if path is None and text is not None:
        return text, name
    raise TypeError("give either path or text=")


def _km_to_m(values: np.ndarray) -> np.ndarray:
    return values * 1000.0


def _mad(values: np.ndarray) -> np.ndarray:
    """A MAD column as written, NaN for GrowClust's -1 (no bootstrap)."""
    return np.where(values < 0.0, np.nan, values)


def read_catalog(
    path: PathLike | None = None, *, text: str | None = None
) -> pd.DataFrame:
    """
    Read a GrowClust relocated catalog (``fout_cat``, e.g. ``out.growclust_cat``).

    Parameters
    ----------
    path : str or PathLike, optional
        The catalog file.
    text : str, optional
        Its text instead of a path.

    Returns
    -------
    pandas.DataFrame
        One row per event of the run's event list, in file order, with the
        names of `aseis.growclust.RESULT_COLUMNS` where they mean the
        same: ``event_id`` (text), ``time`` (relocated origin time,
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
    TypeError
        For both or neither of ``path`` and ``text``.
    ValueError
        For a line that cannot be read (the message names the line).

    Notes
    -----
    `read_events()` with ``fmt=2`` reads the same file as an event list
    (the starting locations of a new run).
    """
    source, name = _source(path, text, "<catalog>")
    d = _growclust.parse_catalog(source, name)
    size = d["cluster_size"]
    return pd.DataFrame(
        {
            "event_id": pd.array(d["id"].astype(str), dtype="str"),
            "time": _times(d["time"]),
            "latitude": d["latitude"],
            "longitude": d["longitude"],
            "depth": _km_to_m(d["depth"]),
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
            "horizontal_uncertainty": _km_to_m(_mad(d["mad_h"])),
            "depth_uncertainty": _km_to_m(_mad(d["mad_z"])),
            "time_uncertainty": _mad(d["mad_t"]),
            "catalog_latitude": d["latitude_cat"],
            "catalog_longitude": d["longitude_cat"],
            "catalog_depth": _km_to_m(d["depth_cat"]),
        }
    )


def read_clusters(
    path: PathLike | None = None, *, text: str | None = None
) -> pd.DataFrame:
    """
    Read a GrowClust cluster file (``fout_clust``, e.g. ``out.growclust_clust``).

    Parameters
    ----------
    path : str or PathLike, optional
        The cluster file.
    text : str, optional
        Its text instead of a path.

    Returns
    -------
    pandas.DataFrame
        One row per event line, in file order (the clusters of at least
        ``nbranch_min`` events): ``cluster``, ``cluster_size`` (its
        header's), ``event_id`` (text), ``event_number`` (1-based serial
        number), ``latitude``, ``longitude``, ``depth`` (m below sea
        level), ``x``, ``y`` and ``z`` (km east, north and down of the
        cluster's centroid), ``catalog_depth`` (m; GrowClust adds its
        datum here with station list format 2, the rewrite does not), and
        the centroid of its cluster, from the header:
        ``cluster_latitude``, ``cluster_longitude``, ``cluster_depth`` (m
        below sea level) and ``cluster_time_offset`` (s).

    Raises
    ------
    TypeError
        For both or neither of ``path`` and ``text``.
    ValueError
        For a line that cannot be read, or a header not followed by as
        many event lines of its cluster as its size.
    """
    source, name = _source(path, text, "<clusters>")
    d = _growclust.parse_clusters(source, name)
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
            "depth": _km_to_m(members["depth"]),
            "x": members["x"],
            "y": members["y"],
            "z": members["z"],
            "catalog_depth": _km_to_m(members["depth_cat"]),
            "cluster_latitude": heads["latitude"][head],
            "cluster_longitude": heads["longitude"][head],
            "cluster_depth": _km_to_m(heads["depth"][head]),
            "cluster_time_offset": heads["time_offset"][head],
        }
    )


def read_velocity_model(
    path: PathLike,
    datum: float = 0.0,
    vpvs_factor: float = 1.732,
    gradient_step: float = 0.25,
) -> xr.Dataset:
    """
    Read a GrowClust velocity model as a 1D aseis model
    (`aseis.core.velocity.layered_model()`).

    Parameters
    ----------
    path : str or PathLike
        The velocity model file (``fin_vzmdl``): one ``depth vp vs`` line
        per point (km, km/s), with interfaces as repeated depths.
    datum : float, default 0.0
        GrowClust's datum (km above sea level), from which the file measures depths.
    vpvs_factor : float, default 1.732
        The control file's ``vpvs_factor``: a Vs of 0 is Vp / vpvs_factor.
    gradient_step : float, default 0.25
        Largest thickness (km) of the layers that replace a velocity gradient.

    Returns
    -------
    xarray.Dataset
        Constant-velocity layers with depths in km below sea level (the
        file's depths minus ``datum``); the last point's velocities
        continue below it as the half-space.

    Raises
    ------
    ValueError
        For a file without points, a line that cannot be read, a point that
        is not finite, depths that decrease, or a point whose velocities are
        not 0 < Vs < Vp.

    Notes
    -----
    The datum is 0 for station list formats 0 and 1, and the mean
    elevation of the listed stations for format 2. A ``vpvs_factor`` below
    0.01 means the square root of 3, as in GrowClust.

    GrowClust interpolates velocities linearly between points at different
    depths, while an aseis model is made of constant-velocity layers. A
    gradient therefore becomes layers of at most ``gradient_step``, each
    at the mean velocity of its depth range; points at different depths
    with the same velocities make one layer.
    """
    return velocity_model_of(_text(path), str(path), datum, vpvs_factor, gradient_step)


def velocity_model_of(
    text: str, name: str, datum: float, vpvs_factor: float, gradient_step: float
) -> xr.Dataset:
    """`read_velocity_model()` of the file's ``text`` (``name`` names
    it in error messages)."""
    d = _growclust.parse_velocity_model(text, name)
    depth, vp, vs = d["depth"], d["vp"], d["vs"]
    if not gradient_step > 0:
        raise ValueError(f"gradient_step must be positive, got {gradient_step}")
    if not len(depth):
        raise ValueError(f"{name}: the velocity model has no points")
    if vpvs_factor < 0.01:  # GrowClust's default (Config::effective_vpvs)
        vpvs_factor = np.sqrt(3.0)
    vs = np.where(vs == 0.0, vp / vpvs_factor, vs)
    bad = ~np.isfinite(depth + vp + vs) | ~((vs > 0) & (vs < vp))
    if bad.any():
        raise ValueError(
            f"{name}: velocity model point {int(np.argmax(bad)) + 1} must be "
            "finite with 0 < Vs < Vp"
        )
    if np.any(np.diff(depth) < 0):
        raise ValueError(f"{name}: velocity model depths must not decrease")
    model = layered_model_from_profile(depth, vp, vs, gradient_step=gradient_step)
    # (the datum subtracted from the layer tops, as GrowClust's depths are)
    return layered_model(model["depth"].values - datum, model["vp"], model["vs"])


__all__ = [
    "read_catalog",
    "read_clusters",
    "read_differential_times",
    "read_events",
    "read_stations",
    "read_velocity_model",
]
