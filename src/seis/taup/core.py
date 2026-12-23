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
from collections.abc import Mapping, Sequence
from types import MappingProxyType

import numpy as np
import pandas as pd
import xarray as xr

from seis._patch import Spool
from seis._seis import taup as _taup
from seis.citations import cite
from seis.core import _warn, geo
from seis.core import grid as G
from seis.core._params import Defaults, reject_unknown
from seis.core.proj import Projection, as_projection
from seis.core.select import usable_origins
from seis.core.stations import (
    StationsLike,
    at_sea_level,
    channel_table,
    first_channels,
    warn_split_positions,
)
from seis.core.tables import to_tables
from seis.core.times import from_seconds
from seis.core.velocity import (
    _PROFILE_COLUMN,
    check_layered_model,
    is_layered,
    layer_nodes,
    require_1d,
)
from seis.warnings import DepthClampedWarning, EventSkippedWarning, PhaseSkippedWarning

DEFAULTS = Defaults(_taup.DEFAULTS)
"""
Defaults of the keywords left ``None`` (read-only): ``velocity_model``
(iasp91), ``phases`` (TauP's ``ttall``), ``receiver_depth`` (m) and, for
`travel_time_table()` and `travel_time_grids()`, ``grid_phases`` (P the
first of TauP's ``ttp`` phases, S of ``tts``), ``grid_spacing``,
``max_distance`` and ``max_depth`` (m). Each key is the keyword it is the
default of.
"""

LIMITS = MappingProxyType(dict(_taup.LIMITS))
"""
Largest inputs of a call (read-only; more are a ValueError):
``max_queries`` (queries of `travel_times_arrays()`, `travel_times()`
and the ray path functions, nodes of a table), ``max_points`` (points of
one call of `ray_paths_arrays()`, `pierce_points_arrays()` and their
catalog forms: at the limit an ``_arrays`` form peaks at about 0.6 GB
of memory, a catalog form at about 0.9 GB plus about 200 bytes for each
event-station pair, as `travel_times()` takes), ``max_extra_depths`` (the
``extra_depths`` of the pierce point functions) and
``max_slowness_layers`` (the slowness layers a model may need per wave,
unless it has more than an eighth of that in layers; then 8 per layer).
"""

MODELS = tuple(_taup.BUILTIN)
"""The bundled models, by name (any case): ``ak135``, ``iasp91``, ``prem``."""

# Smallest planet (radius, m) a TauP profile may describe unless its attrs
# state the radius: a profile runs from the surface to the planet's centre,
# so a crustal model read as one would be a planet tens of km across.
_MIN_RADIUS = 1.0e6
_PROFILE_COLUMNS = ("depth", "vp", "vs")
_DISCONTINUITIES = ("moho", "cmb", "iocb")
_CACHE: OrderedDict[bytes, object] = OrderedDict()
_CACHE_SIZE = 16


# ---------------------------------------------------------------- models


def is_profile(model) -> bool:
    """
    Whether ``model`` is a TauP profile (`seis.taup.io`).

    A profile is a table with a column ``discontinuity``, which a layered
    model (`seis.core.velocity.layered_model()`) does not have.

    Parameters
    ----------
    model : object
        Anything.

    Returns
    -------
    bool
        True for a `pandas.DataFrame` with a column ``discontinuity``.
    """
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
    for z, names in zip(depth, model[_PROFILE_COLUMN].fillna(""), strict=True):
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
    down to the centre of a planet of `seis.core.geo.EARTH_RADIUS`, cut at
    sea level (the profile's surface), without a core (its core boundaries
    at the centre).
    """
    model = check_layered_model(model)
    radius = geo.EARTH_RADIUS
    deepest = float(model["depth"].iloc[-1])
    if deepest >= radius:
        raise ValueError(
            f"a layer top at {deepest} m is below the centre of the planet ({radius} m)"
        )
    depth, vp = layer_nodes(model, radius, "P")
    _, vs = layer_nodes(model, radius, "S")
    keep = np.repeat(depth[1::2] > 0.0, 2)
    depth, vp, vs = np.maximum(depth[keep], 0.0), vp[keep], vs[keep]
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


def _model(velocity_model=None):
    """The binding's model of a ``velocity_model`` argument (see
    `travel_times_arrays()`), built on first use."""
    value = DEFAULTS.value("velocity_model", velocity_model)
    if isinstance(value, str) and value.lower() in MODELS:
        return _taup.Model.builtin(value)
    if (
        isinstance(value, str)
        and not os.path.splitext(value)[1]
        and not os.path.dirname(value)
        and not os.path.exists(value)
    ):
        raise ValueError(
            f"velocity_model: unknown model {value!r}; the bundled models are "
            f"{', '.join(MODELS)}, or give the path of a model file (ObsPy's "
            "other models, such as ak135f_no_mud, jb or sp6, are the .nd files "
            "in obspy/taup/data)"
        )
    if isinstance(value, str | os.PathLike):
        value = _read_model(value)
    if is_profile(value):
        return _profile_model(value)
    if is_layered(value):
        return _layered_model(value)
    require_1d(value, "TauP", _ONLY_1D)
    raise TypeError(
        "velocity_model is a bundled model's name "
        f"({', '.join(MODELS)}), a model file's path, a TauP profile "
        "(seis.taup.io.read_nd) or a 1D model (seis.core.velocity.layered_model), "
        f"not {type(value).__name__}"
    )


# ---------------------------------------------------------------- phases


def _phase_list(phases, default: str = "phases") -> list[str]:
    """A list of phase names (or groups): one name or a sequence of them."""
    phases = DEFAULTS.value(default, phases)
    if isinstance(phases, str):
        phases = [phases]
    out = list(phases)
    if not out or not all(isinstance(p, str) for p in out):
        raise ValueError(f"phases must be one or more phase names, not {phases!r}")
    return out


def _grid_phases(grid_phases) -> dict[str, list[str]]:
    """Label to phase list of `travel_time_table()`'s ``grid_phases``."""
    grid_phases = DEFAULTS.value("grid_phases", grid_phases)
    if not isinstance(grid_phases, Mapping) or not grid_phases:
        raise ValueError(
            "grid_phases is a mapping of labels to phase lists, such as "
            f"{{'P': ['p', 'P', 'Pn']}}, not {grid_phases!r}"
        )
    out = {}
    for label, names in grid_phases.items():
        if not isinstance(label, str) or not label:
            raise ValueError(f"phase labels must be non-empty text, not {label!r}")
        out[label] = _phase_list(names)
    return out


def _warn_skipped(skipped) -> None:
    _warn.warn_events(
        PhaseSkippedWarning,
        "left out, as the model cannot have them or their arrivals cannot be computed",
        [f"{name} ({reason})" for name, reason in skipped],
        noun="phase(s)",
        count=len(skipped),
        stacklevel=3,
    )


# ---------------------------------------------------------------- arrays


def _vector(name: str, values) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if a.ndim > 1:
        raise ValueError(f"{name} must be a number or a 1D array, not shape {a.shape}")
    return np.atleast_1d(a)


def _queries(source_depth, distance, receiver_depth) -> tuple[np.ndarray, ...]:
    """The source depths, distances and receiver depths of an ``_arrays``
    function, broadcast together."""
    rd = DEFAULTS.value("receiver_depth", receiver_depth)
    return np.broadcast_arrays(
        _vector("source_depth", source_depth),
        _vector("distance", distance),
        _vector("receiver_depth", rd),
    )


@cite("buland1983", "crotwell1999")
def travel_times_arrays(
    source_depth,
    distance,
    *,
    receiver_depth=None,
    phases: str | Sequence[str] | None = None,
    velocity_model=None,
) -> dict[str, np.ndarray]:
    """
    Compute the arrivals of seismic phases for sources and receivers.

    Each query ``k`` is a source at ``source_depth[k]`` and a receiver at
    ``receiver_depth[k]``, ``distance[k]`` apart; the inputs broadcast
    together. Queries run in parallel and the result does not depend on the
    number of threads. Phases the model cannot have are left out with a
    `PhaseSkippedWarning`.

    Parameters
    ----------
    source_depth : float or array_like of float
        Source depths (m below the model's surface, sea level).
    distance : float or array_like of float
        Epicentral distances (m along the model's surface, the arc of a
        sphere of the model's radius: degrees times radius times pi / 180).
    receiver_depth : float or array_like of float, default 0
        Receiver depths (m below the model's surface). For a receiver below
        the source, TauP's phases have no ray going straight down to it (the
        ``Ped`` of TauP 2, which ObsPy lacks); `travel_time_table()` finds it
        by reciprocity.
    phases : str or sequence of str, default ("ttall",)
        TauP phase names (any of TauP's: ``P``, ``pP``, ``PcP``, ``PKiKP``,
        ``Pdiff``, ``P'P'``, ``4kmps``, ``Pv410p``, ...) or groups
        (``ttp``, ``tts``, ``ttp+``, ``tts+``, ``ttbasic``, ``ttall``). A
        name ends with a leg that reaches the receiver, a P or S leg
        (``Pv410p``, not ``Pv410``, which ends at the reflector), or is a
        surface-wave speed (``4kmps``).
    velocity_model : str, os.PathLike or pandas.DataFrame, default "iasp91"
        A bundled model by name (`MODELS`, any case); the path of a TauP
        ``.nd`` or ``.tvel`` file (by its extension, read with
        `seis.taup.io.read_nd()` or `seis.taup.io.read_tvel()`) or of any
        1D model file `seis.io.read_velocity_model()` reads; a TauP profile
        (a table with a column ``discontinuity``, as those readers return),
        whose velocities are linear between its points and which runs from
        the surface to the planet's centre, so a profile of a planet under
        1000 km is refused unless its attrs state the radius (``radius``,
        m); or a 1D layered model, a table without that column
        (`seis.core.velocity.layered_model()`, which a crustal ``.nd`` file
        read with `seis.io.read_velocity_model()` is), which becomes a planet
        of `seis.core.geo.EARTH_RADIUS` m, each layer constant and the last
        down to the centre, cut at sea level. A model is built on
        first use: a bundled one once per process, any other once per
        content (the last 16 are kept), and each keeps its corrections for
        the last 128 pairs of source and receiver depths.

    Returns
    -------
    dict
        One entry per arrival, by query and then by time: ``index`` (the
        query, int64), ``phase`` and ``purist_name`` (the name for the
        actual depths, e.g. ``Pv410p`` for ``Pv410p``, ``P35.0s`` for a
        converted phase at a rounded depth), ``time`` (travel time, s),
        ``ray_parameter`` (s/m at the surface: TauP's s/rad divided by the
        radius), ``takeoff_angle`` (degrees from the downward vertical at the
        source), ``incidence_angle`` (degrees from the vertical at the
        receiver, 0 for a ray arriving from straight below) and
        ``purist_distance`` (m along the surface the ray travels: the
        distance plus any whole laps). Numbers are numpy arrays, text pyarrow
        string arrays (``pd.array(a, dtype="str")`` gives pandas strings;
        ``pd.DataFrame`` of the dict a table).

    Raises
    ------
    ValueError
        For an unknown phase name or one that does not end at the receiver,
        an unknown model name, depths outside the model (negative, or at or
        below its centre), a distance that is not finite, inputs that do not
        broadcast or are not 1D, more queries than ``LIMITS["max_queries"]``,
        or a model that is not valid (a profile of a planet under 1000 km).

    Examples
    --------
    ```python
    from seis import taup

    r = taup.travel_times_arrays(10000.0, 3335847.8, phases=["P", "S"])
    r["time"]  # P and S at 30 degrees from a source at 10 km
    ```
    """
    tm = _model(velocity_model)
    names = _phase_list(phases)
    out = tm.travel_times(*_queries(source_depth, distance, receiver_depth), names)
    _warn_skipped(out.pop("skipped"))
    return out


# ---------------------------------------------------------------- catalogs


def _event_rows(catalog):
    """The events' reference origins with a time, position and depth."""
    ref, usable, _ = usable_origins(to_tables(catalog, read_picks=False))
    _warn.warn_events(
        EventSkippedWarning,
        "left out (no reference origin with a time, latitude, longitude and depth)",
        ref.loc[~usable, "event_id"],
        stacklevel=3,
    )
    return ref[usable].reset_index(drop=True)


class _Pairs:
    """
    The queries of a catalog function: every event (its reference origin)
    at every station (its first channel), in that order, with the model's
    top at the station (`_tops()`), the source and receiver depths in the
    model (sources above its top moved down to it, with a
    `DepthClampedWarning`) and the distances (m along the model's surface,
    great-circle arcs on its sphere).
    """

    def __init__(self, catalog, stations, tm, datum):
        ref = _event_rows(catalog)
        chans = first_channels(channel_table(stations)).reset_index(drop=True)
        top, receiver_depth, receiver_sea = _tops(chans, datum)
        ne, ns = len(ref), len(chans)
        if ne * ns > LIMITS["max_queries"]:
            raise ValueError(
                f"{ne} events at {ns} stations are more than "
                f"{LIMITS['max_queries']} queries; split the catalog"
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
            DepthClampedWarning,
            "above the model's top, moved down to it",
            ref["event_id"].iloc[np.unique(e[above])],
            stacklevel=3,
        )
        self.source_depth = np.maximum(source_depth, 0.0)
        self.receiver_depth = receiver_depth[s]
        self.top = top[s]
        # The depths (m below sea level) of the sources and receivers.
        self.source_sea = np.where(above, 0.0 - self.top, depth)
        self.receiver_sea = receiver_sea[s]
        self.ref, self.chans, self.event, self.station = ref, chans, e, s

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
    ground = at_sea_level(table)["elevation"].to_numpy(dtype=np.float64)
    if datum is None:
        top = ground
    else:
        datum = float(datum)
        if not math.isfinite(datum):
            raise ValueError(f"datum must be finite, not {datum}")
        top = np.full(len(table), datum)
    height = ground - table["depth"].to_numpy(dtype=np.float64)
    depth = top - height
    above = np.flatnonzero(depth < 0)
    if len(above):
        i = above[0]
        name = ".".join(str(table[c].iloc[i]) for c in ("network", "station"))
        raise ValueError(
            f"station {name}'s receiver is above the model's top ({top[i]} m "
            "above sea level): give a higher datum"
        )
    return top, depth, 0.0 - height  # (no -0.0)


@cite("buland1983", "crotwell1999")
def travel_times(
    catalog,
    stations: StationsLike,
    velocity_model=None,
    *,
    phases: str | Sequence[str] | None = None,
    datum: float | None = None,
) -> pd.DataFrame:
    """
    Compute the arrivals of seismic phases from events at stations.

    Each event's reference origin (its preferred one, else its last) is the
    source; each station's first channel (`seis.core.stations`) is the
    receiver. Distances are great-circle arcs on the model's sphere (TauP's
    and ObsPy's, without ellipticity corrections). The model's surface hangs
    at ``datum`` (as in `seis.greens`): a source's depth in the model is its
    ``depth + datum``, a receiver's ``datum - (elevation - burial depth)``.

    Parameters
    ----------
    catalog : Catalog, EventTables or Mapping
        Anything `seis.core.tables.to_tables()` reads. Events without a
        reference origin with a time and a position are left out with an
        `EventSkippedWarning`; sources above the model's top are moved down
        to it with a `DepthClampedWarning`.
    stations : Inventory or DataFrame
        Station coordinates (`seis.core.stations.channel_table()`); one
        receiver per network and station, at its first channel's elevation
        less its burial depth (missing ones count as 0, elevations with a
        `seis.warnings.MissingElevationWarning`).
    velocity_model : str, os.PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times_arrays()`.
    phases : str or sequence of str, default ("ttall",)
        TauP phase names or groups, as for `travel_times_arrays()`.
    datum : float, optional
        Elevation of the model's surface (m above sea level). If None, each
        station's ground (its elevation): each source-station pair then sees
        the model below that station. With a datum, every receiver must be
        at or below it.

    Returns
    -------
    pandas.DataFrame
        One row per arrival, by event, station and time: ``event_id``,
        ``network``, ``station``, ``distance`` (m along the model's surface),
        ``phase``, ``time`` (the predicted arrival, UTC ``datetime64[ns]``),
        ``travel_time`` (s), ``ray_parameter`` (s/m), ``takeoff_angle`` and
        ``incidence_angle`` (degrees), ``purist_distance`` (m) and
        ``purist_name``, as `travel_times_arrays()` describes them.

    Raises
    ------
    ValueError
        As `travel_times_arrays()`, for a receiver above ``datum``, or for an
        arrival after 2262 (the end of ``datetime64[ns]``).
    """
    tm = _model(velocity_model)
    names = _phase_list(phases)
    q = _Pairs(catalog, stations, tm, datum)
    out = tm.travel_times(q.source_depth, q.distance, q.receiver_depth, names)
    _warn_skipped(out.pop("skipped"))
    k = out.pop("index")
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


#: ObsPy's keywords of the pierce point functions that seis names otherwise.
_REPLACED = {
    "add_depth": (
        "use extra_depths, in m (ObsPy's add_depth is in km); "
        "seis.taup.compat keeps add_depth"
    ),
}


def _extra_depths(extra_depths) -> np.ndarray:
    if extra_depths is None:
        return np.empty(0)
    extra = _vector("extra_depths", extra_depths)
    if not np.isfinite(extra).all():
        raise ValueError(f"extra_depths must be finite, not {extra}")
    return extra


_POINT_COLUMNS = (
    "index",
    "arrival",
    "phase",
    "purist_name",
    "ray_parameter",
    "point_distance",
    "point_depth",
    "point_time",
)


def _points(out: dict) -> dict:
    """The ``_arrays`` result of the binding's ``ray_paths`` or
    ``pierce_points``."""
    return {name: out[name] for name in _POINT_COLUMNS}


@cite("buland1983", "crotwell1999")
def ray_paths_arrays(
    source_depth,
    distance,
    *,
    receiver_depth=None,
    phases: str | Sequence[str] | None = None,
    velocity_model=None,
) -> dict[str, np.ndarray]:
    """
    Compute the ray paths of seismic phases for sources and receivers.

    The arrivals of `travel_times_arrays()`, each with its path through the
    model: a point at the bottom (going down) or top (going up) of every
    slowness layer the ray crosses and where it turns, with the distance
    and time travelled to it, from the source to the receiver. The ray
    parameters are refined further than for travel times (to 1e-6 s/rad,
    as ObsPy's ``get_ray_paths``), so times can differ from
    `travel_times_arrays()`'s in the last milliseconds.

    Parameters
    ----------
    source_depth : float or array_like of float
        Source depths (m below the model's surface, sea level).
    distance : float or array_like of float
        Epicentral distances (m along the model's surface).
    receiver_depth : float or array_like of float, default 0
        Receiver depths (m below the model's surface).
    phases : str or sequence of str, default ("ttall",)
        TauP phase names or groups, as for `travel_times_arrays()`.
    velocity_model : str, os.PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times_arrays()`.

    Returns
    -------
    dict
        One entry per point, by query, then arrival (by time), then along
        the ray from the source: ``index`` (the query, int64), ``arrival``
        (the arrival's number in the result, 0, 1, ..., int64: the points
        of one arrival share it), ``phase`` and ``purist_name`` (as
        `travel_times_arrays()`), ``ray_parameter`` (the arrival's, s/m),
        and the point's ``point_distance`` (m along the model's surface
        from the source, laps included: the angle travelled times the
        radius), ``point_depth`` (m below the model's surface) and
        ``point_time`` (s from the source). Numbers are numpy arrays, text
        pyarrow string arrays (``pd.DataFrame`` of the dict is a table).

    Raises
    ------
    ValueError
        As `travel_times_arrays()`, or for more points than
        ``LIMITS["max_points"]``.

    Examples
    --------
    ```python
    from seis import taup

    r = taup.ray_paths_arrays(10000.0, 3335847.8, phases=["P", "PcP"])
    r["point_distance"], r["point_depth"]  # the paths of P and PcP at 30 degrees
    ```
    """
    tm = _model(velocity_model)
    names = _phase_list(phases)
    out = tm.ray_paths(*_queries(source_depth, distance, receiver_depth), names)
    _warn_skipped(out["skipped"])
    return _points(out)


@cite("buland1983", "crotwell1999")
def pierce_points_arrays(
    source_depth,
    distance,
    *,
    receiver_depth=None,
    phases: str | Sequence[str] | None = None,
    extra_depths=None,
    velocity_model=None,
    **extra,
) -> dict[str, np.ndarray]:
    """
    Compute where the rays of seismic phases cross the model's
    discontinuities.

    The arrivals of `ray_paths_arrays()`, each with its pierce points: the
    source, the points where the ray crosses a discontinuity of the model,
    the receiver's depth or one of ``extra_depths``, where it turns, and
    the ends of its head or diffracted legs (as ObsPy's
    ``get_pierce_points``). They are computed apart from the paths, with
    times and distances interpolated between the model's sampled rays, so
    they are not points of `ray_paths_arrays()`: where a path crosses the
    same depth they mostly agree to about 1e-6 of the distance, but near
    a turn or in a triplication they can be far apart, as ObsPy's (in
    iasp91, S at 9.13 degrees from 108 km crosses its source's depth 20 km
    and 4.5 s from its pierce point there; the second S at 12.4 degrees
    from 200 km crosses 210 km 187 km from it).

    Parameters
    ----------
    source_depth : float or array_like of float
        Source depths (m below the model's surface, sea level).
    distance : float or array_like of float
        Epicentral distances (m along the model's surface).
    receiver_depth : float or array_like of float, default 0
        Receiver depths (m below the model's surface).
    phases : str or sequence of str, default ("ttall",)
        TauP phase names or groups, as for `travel_times_arrays()`.
    extra_depths : float or array_like of float, optional
        More depths (m below the model's surface) to give the pierce
        points at (ObsPy's ``add_depth``, which is in km). They are no
        discontinuities: a phase named with a depth (``P410s``) still
        converts at the discontinuity closest to it. A source, receiver or
        extra depth within 1 mm of a discontinuity is at the
        discontinuity, and an extra depth within 1 mm of the source's, the
        receiver's or an earlier extra depth is that depth.
    velocity_model : str, os.PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times_arrays()`.
    **extra
        No other keywords: an unknown one raises ``TypeError``, as Python
        does, and ObsPy's ``add_depth`` raises ``TypeError`` naming its
        replacement.

    Returns
    -------
    dict
        The entries of `ray_paths_arrays()`, one per pierce point. A point
        at a source, receiver or extra depth has that depth exactly
        (``r["point_depth"] == 300000.0`` selects the points at an extra
        depth of 300 km).

    Raises
    ------
    ValueError
        As `ray_paths_arrays()`, for an extra depth that is not finite or
        not in the model, or for more than ``LIMITS["max_extra_depths"]``.

    Examples
    --------
    ```python
    from seis import taup

    r = taup.pierce_points_arrays(10000.0, 5559746.3, phases="P", extra_depths=300000.0)
    r["point_distance"][r["point_depth"] == 300000.0]  # where P crosses 300 km
    ```
    """
    reject_unknown("pierce_points_arrays", extra, _REPLACED)
    tm = _model(velocity_model)
    names = _phase_list(phases)
    out = tm.pierce_points(
        *_queries(source_depth, distance, receiver_depth),
        names,
        _extra_depths(extra_depths),
    )
    _warn_skipped(out["skipped"])
    return _points(out)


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


def _path_table(q: _Pairs, out: dict, radius: float) -> pd.DataFrame:
    """The DataFrame of `ray_paths()` or `pierce_points()` from the
    binding's points of the queries ``q`` (with their depths below sea
    level in ``sea_depth``, if given, else the model's depths less its
    top), the source's and receiver's depths kept exact. The positions and
    times are computed in chunks of `_CHUNK` points, each query's great
    circle once per chunk."""
    k = out["index"]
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
    velocity_model=None,
    *,
    phases: str | Sequence[str] | None = None,
    datum: float | None = None,
) -> pd.DataFrame:
    """
    Compute the ray paths of seismic phases from events to stations.

    The arrivals of `travel_times()` (events, stations, distances and
    ``datum`` as there), each with its path through the model as
    `ray_paths_arrays()` gives it, placed on the great circle from the
    event to the station.

    Parameters
    ----------
    catalog : Catalog, EventTables or Mapping
        Anything `seis.core.tables.to_tables()` reads, as for
        `travel_times()`.
    stations : Inventory or DataFrame
        Station coordinates, as for `travel_times()`.
    velocity_model : str, os.PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times_arrays()`.
    phases : str or sequence of str, default ("ttall",)
        TauP phase names or groups, as for `travel_times_arrays()`.
    datum : float, optional
        Elevation of the model's surface (m above sea level), as for
        `travel_times()`.

    Returns
    -------
    pandas.DataFrame
        One row per point, by event, station, arrival (by time) and along
        the ray from the source: ``event_id``, ``network``, ``station``,
        ``arrival`` (the arrival's number in the result, 0, 1, ...: the
        rows of one arrival share it), ``phase``, ``purist_name``,
        ``ray_parameter`` (s/m), and the point's ``point_distance`` (m
        along the model's surface from the source, laps included),
        ``point_depth`` (m below sea level), ``point_latitude`` and
        ``point_longitude`` (degrees, longitudes in [-180, 180), on the
        great circle from the event through the station, on the model's
        sphere), ``point_time`` (when the ray is there, UTC
        ``datetime64[ns]``) and ``point_travel_time`` (s from the origin).
        The ``point_`` prefix keeps them apart from the arrival's
        ``distance``, ``time`` and ``travel_time`` of `travel_times()`.

    Raises
    ------
    ValueError
        As `travel_times()`, or for more points than
        ``LIMITS["max_points"]``.
    """
    tm = _model(velocity_model)
    names = _phase_list(phases)
    q = _Pairs(catalog, stations, tm, datum)
    out = tm.ray_paths(q.source_depth, q.distance, q.receiver_depth, names)
    _warn_skipped(out["skipped"])
    return _path_table(q, _per_point(out), tm.radius)


@cite("buland1983", "crotwell1999")
def pierce_points(
    catalog,
    stations: StationsLike,
    velocity_model=None,
    *,
    phases: str | Sequence[str] | None = None,
    extra_depths=None,
    datum: float | None = None,
    **extra,
) -> pd.DataFrame:
    """
    Compute where the rays of seismic phases from events to stations cross
    the model's discontinuities.

    The arrivals of `travel_times()` (events, stations, distances and
    ``datum`` as there), each with its pierce points as
    `pierce_points_arrays()` gives them, placed on the great circle from
    the event to the station.

    Parameters
    ----------
    catalog : Catalog, EventTables or Mapping
        Anything `seis.core.tables.to_tables()` reads, as for
        `travel_times()`.
    stations : Inventory or DataFrame
        Station coordinates, as for `travel_times()`.
    velocity_model : str, os.PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times_arrays()`.
    phases : str or sequence of str, default ("ttall",)
        TauP phase names or groups, as for `travel_times_arrays()`.
    extra_depths : float or array_like of float, optional
        More depths (m below sea level) to give the pierce points at, as
        for `pierce_points_arrays()`; one above the model's top at a
        station has none there.
    datum : float, optional
        Elevation of the model's surface (m above sea level), as for
        `travel_times()`.
    **extra
        No other keywords, as for `pierce_points_arrays()`.

    Returns
    -------
    pandas.DataFrame
        The columns of `ray_paths()`, one row per pierce point. A point at
        an event's, station's or extra depth has that depth exactly.

    Raises
    ------
    ValueError
        As `ray_paths()`, for an extra depth that is not finite or below
        the model's centre, or for more than ``LIMITS["max_extra_depths"]``.
    """
    reject_unknown("pierce_points", extra, _REPLACED)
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
    return _path_table(q, _merge(parts), tm.radius)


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


def _reach(name: str, value) -> float:
    """The reach ``name`` of a table's axis (m), its default if None."""
    value = float(DEFAULTS.value(name, value))
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return value


def _count(name: str, reach: float, spacing: float) -> int:
    """Number of nodes 0, spacing, ... up to the first at or beyond
    ``reach``."""
    ratio = reach / spacing
    if not ratio <= LIMITS["max_queries"]:
        raise ValueError(
            f"{name} is {ratio:g} times grid_spacing; a table has at most "
            f"{LIMITS['max_queries']} nodes"
        )
    return max(math.ceil(round(ratio, 9)), 1) + 1


def _axes(
    max_distance, max_depth, spacing: float, radius: float, tops=(0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """The distance and depth axes of a table (m; the depths below the
    model's top, which is from ``tops[0]`` to ``tops[1]`` m above sea level,
    down to ``max_depth`` m below sea level under every top), checked before
    they are made."""
    nx = _count("max_distance", _reach("max_distance", max_distance), spacing)
    if (nx - 1) * spacing > math.pi * radius:
        raise ValueError(
            f"the distance axis reaches {(nx - 1) * spacing:g} m, past the antipode "
            f"({math.pi * radius:g} m along the model's surface), where distances "
            "wrap: give a smaller max_distance"
        )
    bottom = _reach("max_depth", max_depth)
    if not bottom + tops[0] > 0:
        raise ValueError(
            f"max_depth ({bottom:g} m below sea level) is above the model's top "
            f"({-tops[0]:g} m below sea level)"
        )
    nz = _count("max_depth", bottom + tops[1], spacing)
    if nx * nz > LIMITS["max_queries"]:
        raise ValueError(
            f"a table of {nx} distances and {nz} depths has more than "
            f"{LIMITS['max_queries']} nodes; use a larger grid_spacing"
        )
    return np.arange(nx) * spacing, np.arange(nz) * spacing


def _spacing(grid_spacing) -> float:
    spacing = float(DEFAULTS.value("grid_spacing", grid_spacing))
    if not (math.isfinite(spacing) and spacing > 0):
        raise ValueError(f"grid_spacing must be finite and > 0, got {spacing!r}")
    return spacing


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


_TABLE_ATTRS = {
    "time": {"units": "s", "long_name": "travel time"},
    "ray_parameter": {"units": "s/m", "long_name": "ray parameter"},
    "takeoff_angle": {"units": "degrees", "long_name": "takeoff angle from down"},
    "incidence_angle": {"units": "degrees", "long_name": "incidence angle from up"},
}


@cite("buland1983", "crotwell1999")
def travel_time_table(
    velocity_model=None,
    *,
    grid_phases: Mapping[str, Sequence[str]] | None = None,
    grid_spacing: float | None = None,
    max_distance: float | None = None,
    max_depth: float | None = None,
    receiver_depth: float | None = None,
) -> xr.Dataset:
    """
    Compute a table of first arrivals by distance and source depth.

    Each node holds the earliest arrival among a label's phases (P: the
    first of TauP's ``p``, ``P``, ``Pn``, ``Pdiff``, ``PKP``, ``PKiKP`` and
    ``PKIKP``), with its ray parameter and angles: the table a program with
    a 1D model interpolates instead of tracing rays. Its ``time`` values are
    what `seis.associate.octo.TravelTimeTable.from_times()` takes (P and S,
    with ``grid_spacing``), and `travel_time_grids()` gives the same times
    as each station's ``TIME2D`` grids for NonLinLoc and GrowClust.

    Parameters
    ----------
    velocity_model : str, os.PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times_arrays()`.
    grid_phases : mapping, default {"P": ("ttp",), "S": ("tts",)}
        Each label (str) of the table's ``phase`` dim and the TauP phase
        names or groups (sequence of str) whose first arrival it holds,
        e.g. ``{"P": ["p", "P", "Pn", "Pg"]}``.
    grid_spacing : float, default 1000.0
        Node spacing (m) of both axes.
    max_distance : float, default 300000.0
        Reach (m along the model's surface) of the distance axis: nodes 0,
        ``grid_spacing``, ... up to the first at or beyond it; at most the
        antipode's distance, pi times the model's radius.
    max_depth : float, default 100000.0
        Bottom (m below the model's surface, sea level) of the source depth
        axis, from 0 as the distance axis.
    receiver_depth : float, default 0
        Depth of the receiver (m below the model's surface). Sources above
        it count the arrivals of the reversed paths too (reciprocity: same
        time and ray parameter, the angles swapped), as TauP's phases lack
        the ray going straight down to a deeper receiver.

    Returns
    -------
    xarray.Dataset
        ``time`` (s), ``ray_parameter`` (s/m at the surface),
        ``takeoff_angle`` (degrees from the downward vertical at the source)
        and ``incidence_angle`` (degrees from the vertical at the receiver)
        on dims ``(phase, distance, depth)``, float64 and read-only, NaN
        where no phase of a label arrives; coordinates ``phase`` (the
        labels), ``distance`` and ``depth`` (m); attrs ``model`` (its name),
        ``spacing`` (m) and ``receiver_depth`` (m). Phases the model cannot
        have give one `PhaseSkippedWarning`.

    Raises
    ------
    ValueError
        For an unknown phase name, a spacing or reach that is not positive,
        a distance past the antipode, a table of more than
        ``LIMITS["max_queries"]`` nodes, or a model that is not valid.

    Examples
    --------
    ```python
    from seis import taup

    table = taup.travel_time_table("ak135", max_distance=200000.0, max_depth=40000.0)
    table.time.sel(phase="P", distance=100000.0, depth=10000.0)
    ```
    """
    tm = _model(velocity_model)
    labels = _grid_phases(grid_phases)
    spacing = _spacing(grid_spacing)
    distance, depth = _axes(max_distance, max_depth, spacing, tm.radius)
    rd = float(DEFAULTS.value("receiver_depth", receiver_depth))
    skipped: list = []
    values = _table(tm, labels, distance, depth, rd, skipped)
    _warn_skipped(skipped)
    dims = ("phase", "distance", "depth")
    return xr.Dataset(
        {k: (dims, v, _TABLE_ATTRS[k]) for k, v in values.items()},
        coords={"phase": list(labels), "distance": distance, "depth": depth},
        attrs={"model": tm.name, "spacing": spacing, "receiver_depth": rd},
    )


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


def _centre_projection(lat: np.ndarray, lon: np.ndarray) -> Projection:
    """Azimuthal equidistant projection around the mean position (the mean
    longitude circular, for networks across the antimeridian)."""
    rad = np.radians(lon)
    centre = math.degrees(math.atan2(np.sin(rad).mean(), np.cos(rad).mean()))
    return Projection.from_trans(
        f"AZIMUTHAL_EQUIDIST WGS-84 {float(lat.mean())!r} {centre!r} 0.0"
    )


@cite("buland1983", "crotwell1999")
def travel_time_grids(
    stations: StationsLike,
    velocity_model=None,
    *,
    projection=None,
    grid_phases: Mapping[str, Sequence[str]] | None = None,
    grid_spacing: float | None = None,
    max_distance: float | None = None,
    max_depth: float | None = None,
    datum: float | None = None,
) -> Spool:
    """
    Compute travel-time grids of each station and phase from a TauP model.

    The grids are `travel_time_table()`'s times as the ``TIME2D`` grids
    (`seis.core.grid`) that `seis.locate.nonlinloc.locate()` and
    `seis.locate.growclust.relocate()` take as ``grids=``, labelled as
    `seis.locate.nonlinloc.travel_time_grids()` labels its own. The model's
    surface hangs at ``datum`` (as in `seis.greens` and `travel_times()`), so
    each grid's depth axis (m below sea level) starts at ``-datum``, and
    stations above sea level keep their elevation. Stations at the same depth
    below the model's top share one read-only table.

    Parameters
    ----------
    stations : Inventory or DataFrame
        Station coordinates (`seis.core.stations.channel_table()`); one grid
        per network, station and location, labelled ``NET_STA_LOC``
        (`seis.core.grid.station_label()`), at the first channel's receiver
        (elevation less burial depth; missing ones count as 0, elevations
        with a `seis.warnings.MissingElevationWarning`); a label
        whose channels or epochs are at different positions gives a
        `seis.warnings.StationPositionWarning`.
    velocity_model : str, os.PathLike or pandas.DataFrame, default "iasp91"
        The model, as for `travel_times_arrays()`.
    projection : Projection or str, optional
        Map projection (`seis.core.proj.Projection` or its text) of the
        grids' frame (their ``source`` attrs); by default azimuthal
        equidistant around the mean station position.
    grid_phases : mapping, default {"P": ("ttp",), "S": ("tts",)}
        Grid phase labels and the TauP phases whose first arrival each
        holds, as for `travel_time_table()` (NonLinLoc and GrowClust use
        ``P`` and ``S``: the default).
    grid_spacing : float, default 1000.0
        Node spacing (m).
    max_distance : float, default 300000.0
        Reach (m) of the distance axis, as for `travel_time_table()`.
    max_depth : float, default 100000.0
        Bottom (m below sea level) that every grid's depth axis reaches.
    datum : float, optional
        Elevation of the model's surface (m above sea level). If None, each
        station's ground (its elevation): each station's grid sees the model
        below that station, its depth axis from ``-elevation``. With a
        datum, every receiver must be at or below it. An event must be below
        the top of every grid that locates it: for events above sea level,
        give a common datum at or above them.

    Returns
    -------
    seis.Spool
        A ``TIME2D`` grid (s) per station and phase
        (``grids.select(station="XX_S01_--", phase="P")[0]``) with
        ``station``, ``source`` (the station's x, y and receiver depth in m
        below sea level), ``phase`` and ``projection`` attrs. The
        distance axis is the arc along the model's surface (m), which the
        locators read as horizontal distance in their frame.

    Raises
    ------
    ValueError
        As `travel_time_table()`, for no stations, or for a receiver above
        ``datum``.
    """
    tm = _model(velocity_model)
    labels = _grid_phases(grid_phases)
    spacing = _spacing(grid_spacing)
    rows = _receivers(stations, datum)
    if not rows:
        raise ValueError("no stations")
    lat, lon, top, z = (np.array(v) for v in zip(*rows.values(), strict=True))
    distance, depth = _axes(
        max_distance, max_depth, spacing, tm.radius, (top.min(), top.max())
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
    for label, xi, yi, ti, zi, z0i in zip(rows, x, y, top, z, z0, strict=True):
        times = tables[zi]
        for k, phase in enumerate(labels):
            grid = G.make_grid(
                times[k],
                grid_type="TIME2D",
                origin=(0.0, float(z0i)),
                spacing=(spacing, spacing),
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
    "DEFAULTS",
    "LIMITS",
    "MODELS",
    "is_profile",
    "pierce_points",
    "pierce_points_arrays",
    "ray_paths",
    "ray_paths_arrays",
    "travel_time_grids",
    "travel_time_table",
    "travel_times",
    "travel_times_arrays",
]
