"""
TauP travel times: the public functions of `seis.taup`.

Everything is in SI units (depths m below sea level, distances m along the
model's surface, times s, ray parameters s/m, angles degrees); the Rust
crate keeps TauP's km and degrees and the binding converts at its boundary.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
import pandas as pd

from seis._patch import Spool
from seis._seis import taup as _taup
from seis.citations import cite
from seis.core import _warn, geo
from seis.core import grid as G
from seis.core._checks import positive
from seis.core.proj import _centre_projection, as_projection
from seis.core.select import _located_origins
from seis.core.stations import (
    StationsLike,
    _depth_below,
    _model_top,
    at_sea_level,
    channel_table,
    first_channels,
    receiver_elevation,
    warn_split_positions,
)
from seis.core.tables import given_tables
from seis.core.times import from_seconds
from seis.core.traveltime import _nodes
from seis.core.velocity import (
    _PROFILE_COLUMN,
    _check_metres,
    _checked_layers,
    is_layered,
    layer_nodes,
    require_1d,
)
from seis.warnings import AdjustedWarning, DataSkippedWarning

#: The bundled models, by name.
_MODELS = tuple(_taup.BUILTIN)
#: Largest number of queries of a call, and of nodes of a table.
_MAX_QUERIES = _taup.LIMITS["max_queries"]
#: TauP's phases whose first arrival is the P or S of a table or grid.
_FIRST = {"P": ["ttp"], "S": ["tts"]}

# Smallest planet (radius, m) a TauP profile may describe unless its attrs
# state the radius: a profile runs from the surface to the planet's centre,
# so a crustal model read as one would be a planet tens of km across.
_MIN_RADIUS = 1.0e6
_PROFILE_COLUMNS = ("depth", "vp", "vs")
_DISCONTINUITIES = ("moho", "cmb", "iocb")
_CACHE: OrderedDict[bytes, object] = OrderedDict()
_CACHE_SIZE = 16


# ---------------------------------------------------------------- models


def _is_profile(model) -> bool:
    """Whether ``model`` is a TauP profile (`seis.taup.io`): a table with a
    column ``discontinuity``, which a layered model has not."""
    return isinstance(model, pd.DataFrame) and _PROFILE_COLUMN in model.columns


def _floats(model: pd.DataFrame, name: str) -> np.ndarray:
    values = model[name].to_numpy()
    if values.dtype.kind not in "iuf":
        raise ValueError(f"profile {name} must be real numbers, not {values.dtype}")
    return np.ascontiguousarray(values, dtype=np.float64)


def _bounds(model: pd.DataFrame, depth: np.ndarray) -> list[float | None]:
    """The depths (m) of the discontinuities a profile names, None for the
    others."""
    found: dict[str, float] = {}
    column = model[_PROFILE_COLUMN].astype(object).fillna("")
    for z, names in zip(depth, column, strict=True):
        for name in str(names).split():
            if name not in _DISCONTINUITIES:
                raise ValueError(
                    f"profile discontinuity must be {', '.join(_DISCONTINUITIES)} "
                    f"or empty, not {name!r}"
                )
            if found.setdefault(name, float(z)) != z:
                raise ValueError(f"profile discontinuity {name} is at two depths")
    return [found.get(name) for name in _DISCONTINUITIES]


def _check_radius(model: pd.DataFrame, depth: np.ndarray) -> None:
    """Refuse a profile of a planet under ``_MIN_RADIUS``, unless its attrs
    state that radius (the binding refuses depths that are not finite or
    too few)."""
    if depth.size < 2 or not np.isfinite(depth).all():
        return
    radius = float(depth.max())
    stated = model.attrs.get("radius")
    if stated is not None:
        if float(stated) != radius:
            raise ValueError(
                f"the profile's radius attr ({stated} m) is not its deepest "
                f"point ({radius} m), the planet's centre"
            )
        return
    if not radius >= _MIN_RADIUS:
        raise ValueError(
            "a TauP profile runs from the surface to the planet's centre, so this "
            f"one is a planet of radius {radius:g} m. For a crustal or regional "
            "model, give a layered model (seis.io.read_velocity_model(path, "
            "gradient_step=...)), which seis.taup extends to the centre of a "
            f"planet of {geo.EARTH_RADIUS:g} m; a profile of a planet under "
            f"{_MIN_RADIUS:g} m states its radius in attrs['radius']"
        )


def _profile_model(model: pd.DataFrame):
    """The binding's model of a TauP profile."""
    missing = [n for n in _PROFILE_COLUMNS if n not in model.columns]
    if missing:
        raise ValueError(f"a TauP profile needs the columns {missing}")
    depth, vp, vs = (_floats(model, n) for n in _PROFILE_COLUMNS)
    _check_metres(vp)
    _check_radius(model, depth)
    return _build(model.attrs.get("name", "seis"), depth, vp, vs, _bounds(model, depth))


def _build(name, depth, vp, vs, bounds):
    """The binding's model of a profile's arrays and the depths of its Moho
    and core boundaries, built once per content."""
    name = str(name)
    digest = hashlib.blake2b(digest_size=20)
    for a in (depth, vp, vs):
        digest.update(a.tobytes())
        digest.update(b"|")
    digest.update(repr((name, bounds)).encode())
    key = digest.digest()
    found = _CACHE.get(key)
    if found is None:
        found = _taup.Model.from_profile(name, depth, vp, vs, *bounds)
        _CACHE[key] = found
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    else:
        _CACHE.move_to_end(key)
    return found


def _layered_model(model: pd.DataFrame):
    """
    The binding's model of a layered model: each layer's velocities from its
    top to the next layer's (a discontinuity there), the first up to the
    surface (as `seis.core.velocity.velocity_at()` extends it) and the last
    down to the centre of a planet of `seis.core.geo.EARTH_RADIUS`, without a
    core (its core boundaries at the centre).
    """
    model = _checked_layers(model)
    radius = geo.EARTH_RADIUS
    first, deepest = model["depth"].iloc[[0, -1]].tolist()
    if first < 0.0:
        raise ValueError(
            f"velocity_model: its first top is {-first:g} m above sea level, but TauP "
            "counts depths from the model's surface: shift the tops to start at 0, "
            "and count the depths of sources and stations from there "
            f"(datum={-first} does that in the functions that take it)"
        )
    if deepest >= radius:
        raise ValueError(
            f"a layer top at {deepest} m is below the centre of the planet ({radius} m)"
        )
    depth, vp = layer_nodes(model, radius, "P")
    _, vs = layer_nodes(model, radius, "S")
    depth[0] = 0.0
    return _build(model.attrs["name"], depth, vp, vs, [None, radius, radius])


_ONLY_1D = (
    "TauP takes spherically symmetric models: a 1D model, a TauP profile or a "
    "bundled model"
)


def _read_model(path):
    """A model file: a TauP profile (``.nd``, ``.tvel``, compressed or not)
    or a layered model."""
    from seis.io._source import suffix
    from seis.taup import io

    ext = suffix(os.fspath(path))
    if ext == ".nd":
        return io.read_nd(path)
    if ext == ".tvel":
        return io.read_tvel(path)
    import seis.io as sio

    return sio.as_velocity_model(path, program="TauP", only_1d=_ONLY_1D)


def _model(value):
    """The binding's model of a ``velocity_model`` argument, built on first
    use: a bundled one once per process, any other once per content."""
    if isinstance(value, str) and value.lower() in _MODELS:
        return _taup.Model.builtin(value)
    if (
        isinstance(value, str)
        and not os.path.splitext(value)[1]
        and not os.path.dirname(value)
        and not os.path.exists(value)
    ):
        raise ValueError(
            f"velocity_model: unknown model {value!r}; the bundled models are "
            f"{', '.join(_MODELS)}, or give the path of a model file (ObsPy's "
            "other models, such as ak135f_no_mud, jb or sp6, are the .nd files "
            "in obspy/taup/data)"
        )
    if isinstance(value, str | os.PathLike):
        value = _read_model(value)
    if _is_profile(value):
        return _profile_model(value)
    if is_layered(value):
        return _layered_model(value)
    require_1d(value, "TauP", _ONLY_1D)
    raise TypeError(
        "velocity_model is a bundled model's name "
        f"({', '.join(_MODELS)}), a model file's path, a TauP profile "
        "(seis.taup.io.read_nd) or a 1D model (seis.core.velocity.layered_model), "
        f"not {type(value).__name__}"
    )


# ---------------------------------------------------------------- phases


def _phase_list(phases) -> list[str]:
    """A list of phase names (or groups): one name or a sequence of them."""
    out = [phases] if isinstance(phases, str) else list(phases)
    if not out or not all(isinstance(p, str) for p in out):
        raise ValueError(f"phases: must be one or more phase names, got {phases!r}")
    return out


def _first_phases(phases) -> dict[str, list[str]]:
    """TauP's phases of each of the ``phases`` of a table or grid."""
    names = [phases] if isinstance(phases, str) else list(phases)
    if not names or isinstance(phases, dict) or not set(names) <= set(_FIRST):
        raise ValueError(f"phases: must be 'P', 'S' or both, got {phases!r}")
    return {p: _FIRST[p] for p in names}


def _warn_skipped(skipped) -> None:
    _warn.warn_events(
        DataSkippedWarning,
        "left out, as the model cannot have them or their arrivals cannot be computed",
        [f"{name} ({reason})" for name, reason in skipped],
        noun="phase(s)",
        count=len(skipped),
        stacklevel=3,
    )


# ---------------------------------------------------------------- catalogs


class _Pairs:
    """
    The queries of a catalog function: every event (its reference origin)
    at every station (its first channel), in that order, with the model's
    top at the station (`_tops()`), the source and receiver depths in the
    model (sources above its top moved down to it, with an
    `AdjustedWarning`) and the distances (m along the model's surface,
    great-circle arcs on its sphere).
    """

    def __init__(self, catalog, stations, tm, datum):
        ref = _located_origins(given_tables(catalog, read_picks=False))
        chans = first_channels(channel_table(stations)).reset_index(drop=True)
        top, receiver_depth, receiver_sea = _tops(chans, datum)
        ne, ns = len(ref), len(chans)
        if not ns:
            raise ValueError("no stations")
        if ne * ns > _MAX_QUERIES:
            raise ValueError(
                f"{ne} events at {ns} stations are more than "
                f"{_MAX_QUERIES} queries; split the catalog"
            )
        e = np.repeat(np.arange(ne), ns)
        s = np.tile(np.arange(ns), ne)
        self.lat = ref["latitude"].to_numpy(dtype=np.float64)[e]
        self.lon = ref["longitude"].to_numpy(dtype=np.float64)[e]
        self.station_lat = chans["latitude"].to_numpy(dtype=np.float64)[s]
        self.station_lon = chans["longitude"].to_numpy(dtype=np.float64)[s]
        # (in chunks, which bound the great circles' temporaries)
        self.distance = np.empty(ne * ns)
        for start in range(0, ne * ns, _CHUNK):
            rows = slice(start, start + _CHUNK)
            _, _, angle = _great_circle(
                self.lat[rows],
                self.lon[rows],
                self.station_lat[rows],
                self.station_lon[rows],
            )
            self.distance[rows] = angle * tm.radius
        depth = ref["depth"].to_numpy(dtype=np.float64)[e]
        source_depth = depth + top[s]
        above = source_depth < 0
        _warn.warn_events(
            AdjustedWarning,
            "above the model's top, moved down to it",
            ref["event_id"].iloc[np.unique(e[above])],
        )
        self.source_depth = np.maximum(source_depth, 0.0)
        self.receiver_depth = receiver_depth[s]
        self.top = top[s]
        # The depths (m below sea level) of the sources and receivers.
        self.source_sea = np.where(above, 0.0 - self.top, depth)
        self.receiver_sea = receiver_sea[s]
        self.ref, self.chans, self.event, self.station = ref, chans, e, s

    def warn_without(self, k: np.ndarray, names: list[str]) -> None:
        """Warn of the queries that are not in ``k``, those with an arrival of
        the phases ``names``."""
        n = len(self.event)
        if none := np.count_nonzero(np.bincount(k, minlength=n) == 0):
            _warn.warn(
                DataSkippedWarning,
                f"{none} of {n} event-station pair(s) without an arrival of any phase "
                f"asked for ({', '.join(names)}); a wave that leaves the source "
                "upward, as the first of a local event does, is p or s, not P or S; a "
                "station deeper than the source gets no direct wave "
                "(travel_time_table and travel_time_grids have it)",
            )

    def keys(self, k: np.ndarray) -> dict:
        """The ``event_id``, ``network`` and ``station`` columns of queries
        ``k`` (taken in Arrow, without a Python string per row)."""
        import pyarrow as pa

        def take(column: pd.Series, rows: np.ndarray):
            values = pa.array(column.to_numpy(dtype=object), type=pa.large_string())
            return pd.array(values.take(pa.array(rows)), dtype="str")

        return {
            "event_id": take(self.ref["event_id"], self.event[k]),
            "network": take(self.chans["network"], self.station[k]),
            "station": take(self.chans["station"], self.station[k]),
        }


def _tops(table: pd.DataFrame, datum) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The model's top at each row's station (m above sea level: ``datum``, or
    the station's ground, its elevation, if None), the depth of its
    receiver (the elevation less the burial depth) below that top (m), as
    `seis.greens` places them, and below sea level (m). Stations without an
    elevation are at sea level (`seis.core.stations.at_sea_level()`).
    """
    table = at_sea_level(table)
    top = _model_top(table, datum)
    return top, _depth_below(top, table), 0.0 - receiver_elevation(table)  # (no -0.0)


@cite("buland1983", "crotwell1999")
def travel_times(
    catalog,
    stations: StationsLike,
    velocity_model: str | os.PathLike | pd.DataFrame = "iasp91",
    *,
    phases: str | Sequence[str] = ("ttp", "tts"),
    datum: float | None = None,
) -> pd.DataFrame:
    """
    Compute the arrivals of seismic phases from events at stations.

    Distances are great circles between the geographic latitudes on the model's
    sphere, without corrections for the Earth's flattening: in 300 random pairs
    of a far event and a station the first P was 0.6 s off in the median and 2.3 s
    at most, the first S 0.8 s and 4.3 s.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Anything `seis.core.to_tables()` reads. The source is the preferred origin of
        each event, else its last. One above the model's surface counts as at it, with
        an `AdjustedWarning`.
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m). The receiver is
        the first channel of each station.
    velocity_model : str, PathLike or pandas.DataFrame, default "iasp91"
        ``"iasp91"``, ``"ak135"`` or ``"prem"``, the path of a model file, or
        a 1D model (`seis.core.velocity.layered_model()`): see
        [Choose a model](../user-guide/taup.qmd#choose-a-model).
    phases : str or sequence of str, default ("ttp", "tts")
        TauP's names of [phases](../user-guide/taup.qmd#phases) (``"PcP"``)
        or of groups of them: ``"ttp"`` and ``"tts"`` are the waves that can
        be the first P and S, ``"ttall"`` is every phase, as ObsPy gives by
        default. The direct wave of a near event is ``p`` or ``s``, not ``P``
        or ``S``.
    datum : float, optional
        Elevation of the model's surface (m above sea level), at or above
        every station. Without it the surface is the ground of each station, and
        the P and S of a far event are earlier at a higher station, not later (P
        0.3 s for 2000 m at 30 degrees): give it for far events.

    Returns
    -------
    pandas.DataFrame
        A row for each arrival, by event, station and time: ``event_id``,
        ``network``, ``station``, ``distance`` (m along the model's surface),
        ``phase``, ``time`` (UTC), ``travel_time`` (s), ``ray_parameter``
        (s/m), ``takeoff_angle`` (degrees from the downward vertical),
        ``incidence_angle`` (degrees from the vertical at the receiver),
        ``purist_distance`` (m the ray travels along the surface, whole laps
        included) and ``purist_name`` (the phase with its actual depths).

    Examples
    --------
    ```python
    from seis import examples, taup

    ex = examples.load()
    arrivals = taup.travel_times(ex.catalog, ex.inventory, ex.model)
    ```

    More in the [TauP guide](../user-guide/taup.qmd).
    """
    tm = _model(velocity_model)
    names = _phase_list(phases)
    q = _Pairs(catalog, stations, tm, datum)
    out = tm.travel_times(q.source_depth, q.distance, q.receiver_depth, names)
    _warn_skipped(out.pop("skipped"))
    k = out.pop("index")
    q.warn_without(k, names)
    seconds = out["time"]
    origin = q.ref["time"].to_numpy(dtype="datetime64[ns]")[q.event[k]]
    return pd.DataFrame(
        {
            **q.keys(k),
            "distance": q.distance[k],
            "phase": pd.array(out["phase"], dtype="str"),
            "time": from_seconds(seconds, reference=origin),
            "travel_time": seconds,
            "ray_parameter": out["ray_parameter"],
            "takeoff_angle": out["takeoff_angle"],
            "incidence_angle": out["incidence_angle"],
            "purist_distance": out["purist_distance"],
            "purist_name": pd.array(out["purist_name"], dtype="str"),
        }
    )


# ---------------------------------------------------------------- paths


def _extra_depths(extra_depths) -> np.ndarray:
    extra = np.asarray([] if extra_depths is None else extra_depths, dtype=np.float64)
    if extra.ndim > 1:
        raise ValueError(
            f"extra_depths: must be a number or a 1D array, got shape {extra.shape}"
        )
    if not np.isfinite(extra).all():
        raise ValueError(f"extra_depths: must be finite, got {extra}")
    return np.atleast_1d(extra)


def _great_circle(lat, lon, lat2, lon2):
    """
    The great circles from points to second points (degrees) on a sphere:
    the unit vectors of the first points and the unit tangents at them
    toward the second points (both 3 by n), and the angles between the
    points (radians, accurate at every distance). Points within 1e-12
    radians of each other or of antipodes are the same or antipodal (0 or
    pi apart; TauP finds an arrival both ways round for a distance of
    nearly 180 degrees, one at 180): the tangent then points south, or
    north (as GeographicLib's on a sphere, which ObsPy uses).
    """
    p, lam = np.radians(lat), np.radians(lon)
    a = np.stack([np.cos(p) * np.cos(lam), np.cos(p) * np.sin(lam), np.sin(p)])
    p2, lam2 = np.radians(lat2), np.radians(lon2)
    b = np.stack([np.cos(p2) * np.cos(lam2), np.cos(p2) * np.sin(lam2), np.sin(p2)])
    n = np.cross(a, b, axis=0)
    size = np.linalg.norm(n, axis=0)
    cos = (a * b).sum(axis=0)
    flat = size < 1e-12
    north = np.stack([-np.sin(p) * np.cos(lam), -np.sin(p) * np.sin(lam), np.cos(p)])
    north = np.where(cos > 0.0, -1.0, 1.0) * north
    t = np.where(flat, north, np.cross(n, a, axis=0) / np.where(flat, 1.0, size))
    angle = np.where(flat, np.where(cos > 0.0, 0.0, np.pi), np.arctan2(size, cos))
    return a, t, angle


def _azimuth(lat, lon, lat2, lon2) -> np.ndarray:
    """The azimuths (degrees clockwise from north, in (-180, 180]) of the
    great circles of `_great_circle()` at their first points."""
    _, t, _ = _great_circle(lat, lon, lat2, lon2)
    p, lam = np.radians(lat), np.radians(lon)
    north = -np.sin(p) * np.cos(lam) * t[0] - np.sin(p) * np.sin(lam) * t[1]
    north = north + np.cos(p) * t[2]
    east = -np.sin(lam) * t[0] + np.cos(lam) * t[1]
    azimuth = np.degrees(np.arctan2(east, north))
    return np.where(azimuth == -180.0, 180.0, azimuth)


def _along(lat, lon, lat2, lon2, angle, pair=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Latitudes and longitudes (degrees, longitudes in [-180, 180]) of the
    points ``angle`` (radians, negative away from the second point) along
    the great circles of `_great_circle()` from the first points to the
    second ones: point ``i`` on the circle of pair ``pair[i]`` (each circle
    computed once; all points on the first if None).
    """
    pairs = (
        np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (lat, lon, lat2, lon2)
    )
    a, t, _ = _great_circle(*pairs)
    pair = np.zeros(len(angle), dtype=np.intp) if pair is None else pair
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = (c * a[i][pair] + s * t[i][pair] for i in range(3))
    return np.degrees(np.arctan2(z, np.hypot(x, y))), np.degrees(np.arctan2(y, x))


def _signed_angle(distance, purist, radius):
    """The angles (radians) of points ``distance`` (m) along their rays,
    negative for an arrival whose purist distance ``purist`` (m) modulo a
    lap is over half one: its ray left the source away from the station
    (as ObsPy's ``add_geo_to_arrivals``)."""
    lap = np.degrees(purist / radius) % 360.0
    return np.where(lap > 180.0, -1.0, 1.0) * (distance / radius)


#: Points placed on their great circles at once (bounds the temporaries).
_CHUNK = 1 << 20


def _path_table(q: _Pairs, out: dict, radius: float, names: list[str]) -> pd.DataFrame:
    """The DataFrame of `ray_paths()` or `pierce_points()` from the
    binding's points of the queries ``q`` (with their depths below sea
    level in ``sea_depth``, if given, else the model's depths less its
    top), the source's and receiver's depths kept exact. The positions and
    times are computed in chunks of `_CHUNK` points, each query's great
    circle once per chunk."""
    k = out["index"]
    q.warn_without(k, names)
    model_depth = out["point_depth"]
    n = len(k)
    depth = out.pop("sea_depth") if "sea_depth" in out else model_depth - q.top[k]
    lat, lon = np.empty(n), np.empty(n)
    when = np.empty(n, dtype="datetime64[ns]")
    origins = q.ref["time"].to_numpy(dtype="datetime64[ns]")
    for start in range(0, n, _CHUNK):
        rows = slice(start, start + _CHUNK)
        kk, md, chunk = k[rows], model_depth[rows], depth[rows]
        # (the source's depth wins over the receiver's)
        for model, sea in (
            (q.receiver_depth, q.receiver_sea),
            (q.source_depth, q.source_sea),
        ):
            hit = np.flatnonzero(md == model[kk])
            chunk[hit] = sea[kk[hit]]
        angle = _signed_angle(
            out["point_distance"][rows], out["purist_distance"][rows], radius
        )
        queries, pair = np.unique(kk, return_inverse=True)
        lat[rows], east = _along(
            q.lat[queries],
            q.lon[queries],
            q.station_lat[queries],
            q.station_lon[queries],
            angle,
            pair,
        )
        # (longitudes in [-180, 180), as the conventions put them)
        lon[rows] = np.where(east == 180.0, -180.0, east)
        when[rows] = from_seconds(
            out["point_time"][rows], reference=origins[q.event[kk]]
        )
    return pd.DataFrame(
        {
            **q.keys(k),
            "arrival": out["arrival"],
            "phase": pd.array(out["phase"], dtype="str"),
            "purist_name": pd.array(out["purist_name"], dtype="str"),
            "ray_parameter": out["ray_parameter"],
            "point_distance": out["point_distance"],
            "point_depth": depth,
            "point_latitude": lat,
            "point_longitude": lon,
            "point_time": when,
            "point_travel_time": out["point_time"],
        },
        copy=False,
    )


def _per_point(out: dict) -> dict:
    """The binding's points with the purist distance of each point's
    arrival, ``skipped`` popped."""
    purist = out.pop("arrival_purist_distance")
    out.pop("skipped")
    out["purist_distance"] = purist[out["arrival"]]
    return out


@cite("buland1983", "crotwell1999")
def ray_paths(
    catalog,
    stations: StationsLike,
    velocity_model: str | os.PathLike | pd.DataFrame = "iasp91",
    *,
    phases: str | Sequence[str] = ("ttp", "tts"),
    datum: float | None = None,
) -> pd.DataFrame:
    """
    Compute the ray paths of seismic phases from events to stations.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        The events, as for `travel_times()`.
    stations : path, Inventory or pandas.DataFrame
        The stations, as for `travel_times()`.
    velocity_model : str, PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times()`.
    phases : str or sequence of str, default ("ttp", "tts")
        The phases, as for `travel_times()`.
    datum : float, optional
        Elevation of the model's surface (m), as for `travel_times()`.

    Returns
    -------
    pandas.DataFrame
        A row for each point of a ray, from the source to the receiver:
        ``event_id``, ``network``, ``station``, ``arrival`` (0, 1, ..., the
        same for the points of one ray), ``phase``, ``purist_name``,
        ``ray_parameter`` (s/m), ``point_distance`` (m along the model's
        surface from the source), ``point_depth`` (m below sea level),
        ``point_latitude``, ``point_longitude``, ``point_time`` (when the ray
        is there, UTC) and ``point_travel_time`` (s).

    Examples
    --------
    ```python
    from seis import examples, taup

    ex = examples.load()
    paths = taup.ray_paths(ex.catalog, ex.inventory, ex.model)
    ```

    More in the [TauP guide](../user-guide/taup.qmd#rays).
    """
    tm = _model(velocity_model)
    names = _phase_list(phases)
    q = _Pairs(catalog, stations, tm, datum)
    out = tm.ray_paths(q.source_depth, q.distance, q.receiver_depth, names)
    _warn_skipped(out["skipped"])
    return _path_table(q, _per_point(out), tm.radius, names)


@cite("buland1983", "crotwell1999")
def pierce_points(
    catalog,
    stations: StationsLike,
    velocity_model: str | os.PathLike | pd.DataFrame = "iasp91",
    *,
    phases: str | Sequence[str] = ("ttp", "tts"),
    extra_depths=None,
    datum: float | None = None,
) -> pd.DataFrame:
    """
    Compute where the rays of seismic phases from events to stations cross
    the model's discontinuities.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        The events, as for `travel_times()`.
    stations : path, Inventory or pandas.DataFrame
        The stations, as for `travel_times()`.
    velocity_model : str, PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times()`.
    phases : str or sequence of str, default ("ttp", "tts")
        The phases, as for `travel_times()`.
    extra_depths : float or array_like of float, optional
        More depths (m below sea level) to give the points at, at most 64.
    datum : float, optional
        Elevation of the model's surface (m), as for `travel_times()`.

    Returns
    -------
    pandas.DataFrame
        The columns of `ray_paths()`, with a row for each pierce point: the
        source, each discontinuity or extra depth that the ray crosses, where
        it turns, and the receiver.

    Examples
    --------
    ```python
    from seis import examples, taup

    ex = examples.load()
    points = taup.pierce_points(ex.catalog, ex.inventory, ex.model, extra_depths=5000.0)
    points[points["point_depth"] == 5000.0]  # where the rays cross 5 km
    ```

    More in the [TauP guide](../user-guide/taup.qmd#rays).
    """
    tm = _model(velocity_model)
    names = _phase_list(phases)
    depths = _extra_depths(extra_depths)
    q = _Pairs(catalog, stations, tm, datum)
    parts, skipped, made = [], [], 0
    # One call per height of the model's top, which puts the extra depths
    # at their depths in the model (one call when there are no queries);
    # the calls share one limit of points.
    for top in np.unique(q.top) if len(q.top) else [0.0]:
        idx = np.flatnonzero(q.top == top)
        shifted = depths + top
        if np.any(shifted >= tm.radius):
            raise ValueError(
                f"extra_depths {depths[shifted >= tm.radius]} m are below the "
                "model's centre"
            )
        keep = shifted >= 0.0
        out = tm.pierce_points(
            q.source_depth[idx],
            q.distance[idx],
            q.receiver_depth[idx],
            names,
            shifted[keep],
            points_before=made,
        )
        made += len(out["point_depth"])
        skipped += out["skipped"]
        out = _per_point(out)
        out["index"] = idx[out["index"]]
        sea = out["point_depth"] - top
        for model, depth in zip(shifted[keep][::-1], depths[keep][::-1], strict=True):
            sea[out["point_depth"] == model] = depth
        out["sea_depth"] = sea
        parts.append(out)
    _warn_skipped(list(dict(skipped).items()))
    return _path_table(q, _merge(parts), tm.radius, names)


def _merge(parts: list[dict]) -> dict:
    """The points of several calls, in the order of their queries, with
    the arrivals numbered again in that order (one column at a time, each
    part's column freed once joined)."""
    import pyarrow as pa

    if len(parts) == 1:
        return parts[0]
    order = np.argsort(np.concatenate([p["index"] for p in parts]), kind="stable")
    offset, numbers = 0, []
    for p in parts:
        numbers.append(p["arrival"] + offset)
        offset += int(p["arrival"].max()) + 1 if len(p["arrival"]) else 0
    a = np.concatenate(numbers)[order]
    del numbers
    new = np.ones(len(a), dtype=bool)
    new[1:] = a[1:] != a[:-1]
    out = {}
    for name in list(parts[0]):
        values = [p.pop(name) for p in parts]
        if isinstance(values[0], pa.Array):
            out[name] = pa.concat_arrays(values).take(pa.array(order))
        else:
            out[name] = np.concatenate(values)[order]
        del values
    out["arrival"] = np.cumsum(new) - 1
    return out


# ---------------------------------------------------------------- tables


def _count(name: str, reach: float, spacing: float) -> int:
    """Number of nodes 0, spacing, ... up to the first at or beyond
    ``reach``."""
    ratio = reach / spacing
    if not ratio <= _MAX_QUERIES:
        raise ValueError(
            f"{name} is {ratio:g} times grid_spacing; a table has at most "
            f"{_MAX_QUERIES} nodes"
        )
    return max(math.ceil(round(ratio, 9)), 1) + 1


def _axes(
    distance_max, depth_max, spacing: float, radius: float, tops=(0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """The distance and depth axes of a table (m; the depths below the
    model's top, which is from ``tops[0]`` to ``tops[1]`` m above sea level,
    down to ``depth_max`` m below sea level under every top), checked before
    they are made."""
    nx = _count("distance_max", positive("distance_max", distance_max), spacing)
    if (nx - 1) * spacing > math.pi * radius:
        raise ValueError(
            f"the distance axis reaches {(nx - 1) * spacing:g} m, past the antipode "
            f"({math.pi * radius:g} m along the model's surface), where distances "
            "wrap: give a smaller distance_max"
        )
    bottom = positive("depth_max", depth_max)
    if not bottom + tops[0] > 0:
        raise ValueError(
            f"depth_max ({bottom:g} m below sea level) is above the model's top "
            f"({-tops[0]:g} m below sea level)"
        )
    nz = _count("depth_max", bottom + tops[1], spacing)
    if nx * nz > _MAX_QUERIES:
        raise ValueError(
            f"a table of {nx} distances and {nz} depths has more than "
            f"{_MAX_QUERIES} nodes; use a larger grid_spacing"
        )
    return np.arange(nx) * spacing, np.arange(nz) * spacing


def _table(tm, labels, distance, depth, receiver_depth, skipped: list):
    """Each variable of the table, of shape (phase, distance, depth),
    read-only; the phases the model cannot have are added to
    ``skipped``."""
    parts = []
    for names in labels.values():
        part = tm.first_arrivals(distance, depth, receiver_depth, names)
        skipped.extend(s for s in part.pop("skipped") if s not in skipped)
        parts.append(part)
    out = {}
    for k in parts[0]:
        out[k] = np.stack([p[k] for p in parts])
        out[k].flags.writeable = False
    return out


@cite("buland1983", "crotwell1999")
def travel_time_table(
    velocity_model: str | os.PathLike | pd.DataFrame = "iasp91",
    *,
    phases: Sequence[str] = ("P", "S"),
    grid_spacing: float = 1000.0,
    distance_max: float = 300_000.0,
    depth_max: float = 100_000.0,
    receiver_depth: float = 0.0,
) -> pd.DataFrame:
    """
    Compute a table of first arrivals by distance and source depth.

    `seis.associate.real.associate()` computes one from its velocity model.

    Parameters
    ----------
    velocity_model : str, PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times()`.
    phases : sequence of str, default ("P", "S")
        ``"P"``, ``"S"`` or both: the first arrival of any P wave (``p``,
        ``P``, ``Pn``, ...) and of any S wave.
    grid_spacing : float, default 1000.0
        Spacing (m) of the distances and depths.
    distance_max : float, default 300000.0
        Largest distance (m along the model's surface).
    depth_max : float, default 100000.0
        Largest source depth (m below the model's surface).
    receiver_depth : float, default 0.0
        Depth of the receiver (m below the model's surface).

    Returns
    -------
    pandas.DataFrame
        A row for each node: ``phase``, ``depth`` of the source and
        ``distance`` (m), ``travel_time`` (s), ``ray_parameter`` (s/m),
        ``takeoff_angle`` (degrees from the downward vertical) and
        ``incidence_angle`` (degrees from the vertical at the receiver), NaN
        where nothing arrives.

    Examples
    --------
    ```python
    from seis import taup

    table = taup.travel_time_table("ak135", distance_max=200000.0, depth_max=40000.0)
    table.query("phase == 'P' and depth == 10000")  # times by distance
    ```

    More in the [TauP guide](../user-guide/taup.qmd#tables).
    """
    tm = _model(velocity_model)
    labels = _first_phases(phases)
    spacing = positive("grid_spacing", grid_spacing)
    distance, depth = _axes(distance_max, depth_max, spacing, tm.radius)
    rd = float(receiver_depth)
    skipped: list = []
    values = _table(tm, labels, distance, depth, rd, skipped)
    _warn_skipped(skipped)
    values = {"travel_time": values.pop("time"), **values}
    table = _nodes(labels, depth, distance)
    table = table.assign(**{k: v.swapaxes(1, 2).ravel() for k, v in values.items()})
    table.attrs = {"model": tm.name, "spacing": spacing, "receiver_depth": rd}
    return table


def _receivers(stations: StationsLike, datum):
    """label: (latitude, longitude, the model's top m above sea level, the
    receiver's depth m below it) of each grid label, at its first channel
    (`_tops()`)."""
    table = at_sea_level(channel_table(stations))
    labels = [
        G.station_label(n, s, loc)
        for n, s, loc in zip(
            table["network"], table["station"], table["location"], strict=True
        )
    ]
    warn_split_positions(labels, table, "grid label")
    first = table[~pd.Series(labels).duplicated().to_numpy()]
    top, depth, _ = _tops(first, datum)
    rows = zip(first["latitude"], first["longitude"], top, depth, strict=True)
    return {
        label: tuple(float(v) for v in row)
        for label, row in zip(dict.fromkeys(labels), rows, strict=True)
    }


@cite("buland1983", "crotwell1999")
def travel_time_grids(
    stations: StationsLike,
    velocity_model: str | os.PathLike | pd.DataFrame = "iasp91",
    *,
    projection=None,
    phases: Sequence[str] = ("P", "S"),
    grid_spacing: float = 1000.0,
    distance_max: float = 300_000.0,
    depth_max: float = 100_000.0,
    datum: float | None = None,
) -> Spool:
    """
    Compute the travel-time grids of each station for P and S.

    `seis.locate.nonlinloc.locate()` and `seis.locate.growclust.relocate()`
    take them as ``grids``.

    Parameters
    ----------
    stations : path, Inventory or pandas.DataFrame
        The stations, as for `travel_times()`.
    velocity_model : str, PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times()`.
    projection : Projection or str, optional
        Map projection (`seis.core.proj.Projection`) that the stations are
        placed in. Without it, one around the middle of the stations.
    phases : sequence of str, default ("P", "S")
        ``"P"``, ``"S"`` or both, the first arrivals, as for
        `travel_time_table()`.
    grid_spacing : float, default 1000.0
        Spacing (m) of the distances and depths.
    distance_max : float, default 300000.0
        Largest distance (m) from a station.
    depth_max : float, default 100000.0
        Largest depth (m below sea level).
    datum : float, optional
        Elevation of the model's surface (m above sea level), at or above
        every station: the top of the grids, which every event must be below.
        Without it, each grid begins at the ground of its station.

    Returns
    -------
    seis.Spool
        A grid of travel times (s) by distance and depth for each station and
        phase: ``grids.select(station="XX_S01_--", phase="P")[0]``.

    Examples
    --------
    ```python
    from seis import examples, taup

    ex = examples.load()
    grids = taup.travel_time_grids(ex.inventory, ex.model, depth_max=40000.0)
    ```

    More in the [TauP guide](../user-guide/taup.qmd#tables).
    """
    tm = _model(velocity_model)
    labels = _first_phases(phases)
    spacing = positive("grid_spacing", grid_spacing)
    rows = _receivers(stations, datum)
    if not rows:
        raise ValueError("no stations")
    lat, lon, top, z = (np.array(v) for v in zip(*rows.values(), strict=True))
    distance, depth = _axes(
        distance_max, depth_max, spacing, tm.radius, (top.min(), top.max())
    )
    if projection is None:
        projection = _centre_projection(lat, lon)
    projection = as_projection(projection)
    assert projection is not None  # (not None in, not None out)
    x, y = projection.to_xy(lat, lon)
    skipped: list = []
    tables = {
        rd: _table(tm, labels, distance, depth, rd, skipped)["time"]
        for rd in sorted(set(z))
    }
    _warn_skipped(skipped)
    out = []
    z0 = 0.0 - top  # (the grids' top, m below sea level; 0.0 - 0.0 is not -0.0)
    for k, phase in enumerate(labels):
        for label, xi, yi, ti, zi, z0i in zip(rows, x, y, top, z, z0, strict=True):
            grid = G.make_grid(
                tables[zi][k],
                grid_type="TIME2D",
                origin=(0.0, float(z0i)),
                grid_spacing=(spacing, spacing),
                projection=projection,
                x0=0.0,
                dx=spacing,
                station=label,
                source=(float(xi), float(yi), float(zi - ti)),
                phase=phase,
            )
            out.append(grid)
    return Spool(out)


__all__ = [
    "pierce_points",
    "ray_paths",
    "travel_time_grids",
    "travel_time_table",
    "travel_times",
]
