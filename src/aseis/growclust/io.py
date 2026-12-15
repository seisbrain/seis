"""
Readers of GrowClust's input files.

GrowClust's control file names an event list (``fin_evlist``), a station
list (``fin_stlist``), differential times (``fin_xcordat``, text format) and
a velocity model (``fin_vzmdl``). The readers take the format codes the
control file gives (``evlist_fmt``, ``stlist_fmt``, ``tdif_fmt``) and
return the tables :func:`aseis.growclust.relocate_tables` accepts as they
are: depths in m below sea level in the events table, elevations in m,
differential times as travel time 1 minus travel time 2, and event ids as
text in both tables. The files are parsed by the Rust crate's readers, the
ones its control-file driver uses.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aseis._aseis import growclust as _growclust
from aseis.core.velocity import layered_model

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
        :func:`aseis.growclust.relocate_tables`: ``event_id`` (the file's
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
        for :func:`aseis.growclust.relocate_tables`: ``network`` (empty, as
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
        :func:`aseis.growclust.relocate_tables`: ``event_id_1``,
        ``event_id_2`` (ids as text, as :func:`read_events` gives them),
        ``network`` (empty, as :func:`read_stations` gives it),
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


def read_velocity_model(
    path: PathLike,
    datum: float = 0.0,
    vpvs_factor: float = 1.732,
    gradient_step: float = 0.25,
) -> xr.Dataset:
    """
    Read a GrowClust velocity model as a 1D aseis model
    (:func:`aseis.core.velocity.layered_model`).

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
    d = _growclust.parse_velocity_model(_text(path), str(path))
    depth, vp, vs = d["depth"], d["vp"], d["vs"]
    if not gradient_step > 0:
        raise ValueError(f"gradient_step must be positive, got {gradient_step}")
    if not len(depth):
        raise ValueError(f"{path}: the velocity model has no points")
    if vpvs_factor < 0.01:  # GrowClust's default (Config::effective_vpvs)
        vpvs_factor = np.sqrt(3.0)
    vs = np.where(vs == 0.0, vp / vpvs_factor, vs)
    bad = ~np.isfinite(depth + vp + vs) | ~((vs > 0) & (vs < vp))
    if bad.any():
        raise ValueError(
            f"{path}: velocity model point {int(np.argmax(bad)) + 1} must be "
            "finite with 0 < Vs < Vp"
        )
    if np.any(np.diff(depth) < 0):
        raise ValueError(f"{path}: velocity model depths must not decrease")
    tops, layer_vp, layer_vs = [], [], []
    for k in range(len(depth) - 1):
        z1, z2 = depth[k], depth[k + 1]
        if z2 == z1:
            continue  # an interface
        n = max(1, int(np.ceil((z2 - z1) / gradient_step - 1e-9)))
        if vp[k] == vp[k + 1] and vs[k] == vs[k + 1]:
            n = 1
        # Mean velocity of each sublayer: the linear profile at its middle.
        frac = (np.arange(n) + 0.5) / n
        tops.extend(z1 + (z2 - z1) * np.arange(n) / n)
        layer_vp.extend(vp[k] + (vp[k + 1] - vp[k]) * frac)
        layer_vs.extend(vs[k] + (vs[k + 1] - vs[k]) * frac)
    tops.append(depth[-1])  # the half-space
    layer_vp.append(vp[-1])
    layer_vs.append(vs[-1])
    # Neighbouring layers with the same velocities are one layer.
    keep = [0] + [
        k
        for k in range(1, len(tops))
        if (layer_vp[k], layer_vs[k]) != (layer_vp[k - 1], layer_vs[k - 1])
    ]
    return layered_model(
        np.asarray(tops)[keep] - datum,
        np.asarray(layer_vp)[keep],
        np.asarray(layer_vs)[keep],
    )


__all__ = [
    "read_differential_times",
    "read_events",
    "read_stations",
    "read_velocity_model",
]
