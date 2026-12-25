"""Point sources for synthetic seismograms: `source()`, and events as sources."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from seis.citations import cite
from seis.core._mechanism import tensor_from_planes
from seis.core.select import preferred_mechanisms
from seis.core.tables import to_tables
from seis.core.times import from_seconds, to_datetime64
from seis.source.core import seismic_moment

#: The named source time functions (``"step"`` and those with a duration).
SHAPES = ("step", "triangle", "boxcar", "brune")

#: Those that QuakeML names, by its names.
_NAMED = {"triangle": "triangle", "box car": "boxcar"}

#: The moment tensor elements in QuakeML's r, t, p order: r up, t south,
#: p east.
TENSOR_ELEMENTS = ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp")

#: The force elements: east, north, up.
FORCE_ELEMENTS = ("Fe", "Fn", "Fz")


@dataclass(frozen=True)
class Source:
    """
    A point source (built by `source()`).

    Parameters
    ----------
    latitude, longitude : float
        Position (degrees).
    depth : float
        Depth (m below sea level).
    time : numpy.datetime64
        Origin time (UTC, ``datetime64[ns]``): the start of the source time
        function.
    moment_tensor : numpy.ndarray or None
        Final moment tensor (N·m) in QuakeML's r, t, p order,
        `TENSOR_ELEMENTS`.
    force : numpy.ndarray or None
        Final force (N; east, north, up), shape (3,), or a force history,
        shape (n, 3), sampled at ``sampling_rate`` from the origin time.
    source_time_function : str or numpy.ndarray
        One of `SHAPES`, or a moment rate of unit area (1/s) sampled at
        ``sampling_rate``.
    duration : float or None
        Duration of a named shape (s).
    sampling_rate : float or None
        Sampling rate (Hz) of an array source time function or a force
        history.
    """

    latitude: float
    longitude: float
    depth: float
    time: np.datetime64
    moment_tensor: np.ndarray | None
    force: np.ndarray | None
    source_time_function: str | np.ndarray
    duration: float | None
    sampling_rate: float | None

    def replace(self, **changes) -> Source:
        """
        Return a new source with some attributes changed.

        The new source is built by `source()`, so new values are checked
        and converted as there; this one is unchanged.

        Parameters
        ----------
        **changes
            New values of attributes of the source, by name.

        Returns
        -------
        Source
            The new source.

        Examples
        --------
        ```python
        from seis import synthetic

        src = synthetic.source(0.0, 0.0, 5000.0, "2020-01-01", moment_tensor=[1e15] * 6)
        deeper = src.replace(depth=8000.0)
        ```
        """
        names = [f.name for f in dataclasses.fields(self)]
        unknown = sorted(set(changes) - set(names))
        if unknown:
            raise TypeError(f"Source has no attribute {', '.join(unknown)}")
        values = {name: getattr(self, name) for name in names}
        return source(**{**values, **changes})

    def stf_duration(self) -> float:
        """The duration of the source time function (s; 0 for a step)."""
        stf = self.source_time_function
        if isinstance(stf, np.ndarray):
            return len(stf) / float(self.sampling_rate or 1.0)
        return float(self.duration or 0.0)


def _frozen_array(value, shape_ok, name: str) -> np.ndarray:
    arr = np.array(value, dtype=np.float64)
    if not shape_ok(arr.shape):
        raise ValueError(f"{name}: wrong shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: must be finite")
    arr.flags.writeable = False
    return arr


def _finite(value, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: must be a number, got {value!r}") from None
    if not math.isfinite(out):
        raise ValueError(f"{name}: must be finite, got {out}")
    return out


@cite("brune1970")
def source(
    latitude: float,
    longitude: float,
    depth: float,
    time,
    *,
    moment_tensor=None,
    force=None,
    source_time_function=None,
    duration: float | None = None,
    sampling_rate: float | None = None,
) -> Source:
    """
    Build a point source for `seis.synthetic.seismograms()`.

    Parameters
    ----------
    latitude, longitude : float
        Position (degrees).
    depth : float
        Depth (m below sea level). `seismograms()` adds the elevation of the
        station, or ``datum``, to get the depth below the model's top.
    time : time
        Origin time (UTC), where the source time function starts: text, a
        ``datetime64``, a ``datetime`` or an ObsPy ``UTCDateTime``.
    moment_tensor : sequence of 6 float, optional
        Final moment tensor (N·m) in QuakeML's r, t, p order: Mrr, Mtt,
        Mpp, Mrt, Mrp, Mtp, with r up, t south, p east
        ([Conventions](../about/conventions.qmd#moment-tensors-and-forces)).
    force : array_like, optional
        A force (N; east, north, up), shape (3,), shaped in time by the
        source time function; or a force history, shape (n, 3), sampled
        at ``sampling_rate`` from the origin time (linear between samples,
        the last value after the end), which then ignores the source time
        function.
    source_time_function : str or array_like, optional
        ``"step"`` (the default), ``"triangle"``, ``"boxcar"`` or
        ``"brune"`` with ``duration``, or a moment rate of unit area
        (``sum(rate) / sampling_rate == 1``, within 1e-3), sample ``i`` the
        mean rate over ``[i, i + 1) / sampling_rate`` after the origin
        time.
    duration : float, optional
        Duration of a named shape (s): the length of the triangle or
        boxcar, the inverse corner frequency of Brune's ω² source.
    sampling_rate : float, optional
        Sampling rate (Hz) of an array ``source_time_function`` or a force
        history.

    Returns
    -------
    Source
        The source; its arrays are read-only.

    Raises
    ------
    ValueError
        For a missing moment tensor and force, bad values or shapes, or a
        duration or sampling rate missing where needed.

    Examples
    --------
    ```python
    from seis import synthetic

    src = synthetic.source(
        35.0, -117.0, 8000.0, "2020-01-01",
        moment_tensor=[1e15, -1e15, 0.0, 0.0, 0.0, 0.0],
        source_time_function="triangle", duration=1.0,
    )
    ```
    """
    lat = _finite(latitude, "latitude")
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"latitude: must be in [-90, 90], got {lat}")
    lon = _finite(longitude, "longitude")
    dep = _finite(depth, "depth")
    start = to_datetime64(time)
    if start.shape or np.isnat(start):
        raise ValueError(f"time: must be one time, got {time!r}")
    ns = np.datetime64(int(start.astype(np.int64)), "ns")
    if moment_tensor is None and force is None:
        raise ValueError("a source needs a moment_tensor, a force or both")
    mt = (
        None
        if moment_tensor is None
        else _frozen_array(moment_tensor, lambda s: s == (6,), "moment_tensor")
    )
    f = (
        None
        if force is None
        else _frozen_array(
            force,
            lambda s: s == (3,) or (len(s) == 2 and s[1] == 3 and s[0] > 0),
            "force (shape (3,) or (n, 3))",
        )
    )
    stf = "step" if source_time_function is None else source_time_function
    sr = None if sampling_rate is None else _finite(sampling_rate, "sampling_rate")
    if sr is not None and sr <= 0:
        raise ValueError(f"sampling_rate: must be finite and positive, got {sr}")
    dur = None if duration is None else _finite(duration, "duration")
    if isinstance(stf, str):
        if stf not in SHAPES:
            raise ValueError(
                f"source_time_function: must be one of {SHAPES} or an array, "
                f"got {stf!r}"
            )
        if stf == "step" and dur is not None:
            raise ValueError("a step has no duration")
        if stf != "step" and (dur is None or dur <= 0):
            raise ValueError(f"a {stf} needs a positive duration")
    else:
        stf = _frozen_array(
            stf, lambda s: len(s) == 1 and s[0] > 0, "source_time_function"
        )
        if sr is None:
            raise ValueError("an array source_time_function needs a sampling_rate")
        if dur is not None:
            raise ValueError("an array source_time_function takes no duration")
        area = float(stf.sum()) / sr
        if abs(area - 1.0) > 1e-3:
            raise ValueError(
                f"the moment rate must have unit area (sum / sampling_rate = 1), "
                f"not {area}"
            )
    if f is not None and f.ndim == 2 and sr is None:
        raise ValueError("a force history needs a sampling_rate")
    return Source(
        latitude=lat,
        longitude=lon,
        depth=dep,
        time=ns,
        moment_tensor=mt,
        force=f,
        source_time_function=stf,
        duration=dur,
        sampling_rate=sr,
    )


class _Event(NamedTuple):
    """What an event gives a source: its id, the row of its origin, the row of
    its mechanism and the moment tensor of that (each None without one), and
    the rows of its magnitudes."""

    id: str
    origin: Any
    mechanism: Any
    moment_tensor: Any
    magnitudes: list


def _rows(table: pd.DataFrame, *columns: str) -> dict[str, list]:
    """The rows of a table, with their id and ``columns``, by their event."""
    out: dict[str, list] = {}
    rows = table[["event_id", "resource_id", *columns]]
    for row in rows.itertuples(index=False):
        out.setdefault(row.event_id, []).append(row)
    return out


def _own(event: str, rows: list, rid: str, what: str, kind: str):
    """The row called ``rid`` of those of an event, or an error: an id of
    another event's object is none of this one's."""
    for row in rows:
        if row.resource_id == rid:
            return row
    raise ValueError(f"event {event}: {what} {rid} names none of its {kind}")


def events(catalog) -> list[_Event]:
    """
    The events of a catalog (what `seis.core.tables.to_tables()` reads) as
    sources (conventions.qmd, Green's functions): their preferred, else first,
    focal mechanism, and the origin its moment tensor was computed at (the
    ``derived_origin_id``), else the preferred origin, else the last. An id
    naming none of the event's own origins or mechanisms raises, as does an
    origin without a time, a position or a depth.
    """
    tables = to_tables(catalog, read_picks=False)
    position = ["time", "latitude", "longitude", "depth"]
    origins = _rows(tables.origins, *position, "origin_type")
    chosen = preferred_mechanisms(tables)
    planes = _rows(chosen, "strike_1", "dip_1", "rake_1", "moment_tensor")
    magnitudes = _rows(tables.magnitudes, "preferred", "magnitude", "magnitude_type")
    out = []
    ids = ["event_id", "preferred_focal_mechanism_id", "preferred_origin_id"]
    for name, best, located in zip(*(tables.events[c] for c in ids), strict=True):
        given = planes.get(name, [])
        mechanism = given[0] if given else None
        if best:  # the one chosen, unless the id is none of the event's
            what = "preferred_focal_mechanism_id"
            mechanism = _own(name, given, best, what, "focal mechanisms")
        mt = next(iter(() if mechanism is None else mechanism.moment_tensor), None)
        given = origins.get(name, [])
        origin = given[-1] if given else None
        if mt is not None and mt.derived_origin_id is not None:
            what = "the moment tensor's derived_origin_id"
            origin = _own(name, given, mt.derived_origin_id.id, what, "origins")
        elif located:
            origin = _own(name, given, located, "preferred_origin_id", "origins")
        if origin is None or any(pd.isna(getattr(origin, c)) for c in position):
            raise ValueError(
                f"event {name} has no origin with a time, position and depth"
            )
        out.append(_Event(name, origin, mechanism, mt, magnitudes.get(name, [])))
    return out


def centroid_delay(src: Source) -> float:
    """
    The time (s) from the start of a source's source time function to its
    centroid, the first moment of its moment rate: 0 for a step, half the
    duration for a triangle or boxcar, the duration / π for Brune's
    (``t/τ² exp(-t/τ)`` with ``τ = duration / 2π`` has it at ``2τ``), and
    for an array the mean time of its samples, each held for one sample.
    """
    stf = src.source_time_function
    if isinstance(stf, np.ndarray):
        assert src.sampling_rate is not None  # source() requires it
        held = np.arange(len(stf)) + 0.5
        return float((held * stf).sum() / stf.sum()) / src.sampling_rate
    share = {"step": 0.0, "triangle": 0.5, "boxcar": 0.5, "brune": 1.0 / math.pi}
    return share[stf] * float(src.duration or 0.0)


def at_origin(origin, **options) -> Source:
    """`source()` at the origin of an event: its source time function starts at
    the origin time, or, where that is a centroid's
    (``origin_type="centroid"``), its `centroid_delay()` before it."""
    position = origin.latitude, origin.longitude, origin.depth
    src = source(*position, origin.time, **options)
    if origin.origin_type != "centroid":
        return src
    return src.replace(time=from_seconds(-centroid_delay(src), src.time))


def _moment(event: _Event) -> float | None:
    """The scalar moment of an event (N·m): its moment tensor's, else that of
    its preferred, else first, Mw."""
    mt = event.moment_tensor
    if mt is not None and mt.scalar_moment is not None:
        return float(mt.scalar_moment)
    for row in sorted(event.magnitudes, key=lambda row: not row.preferred):
        if row.magnitude_type.lower().startswith("mw") and not math.isnan(
            row.magnitude
        ):
            return float(seismic_moment(row.magnitude))
    return None


def _event_source(event: _Event) -> Source:
    """The source of an event: at its origin (`at_origin()`), with its moment
    tensor, or its first nodal plane with the scalar moment or Mw. A triangle
    or box car source time function of the moment tensor is kept; otherwise a
    step."""
    if event.mechanism is None:
        raise ValueError(f"event {event.id} has no focal mechanism")
    mt, plane = event.moment_tensor, event.mechanism
    shape, duration = "step", None
    stf = None if mt is None else mt.source_time_function
    if stf is not None and stf.duration and stf.type in _NAMED:
        shape, duration = _NAMED[stf.type], float(stf.duration)
    if mt is not None and mt.tensor is not None:
        t = mt.tensor
        tensor = [t.m_rr, t.m_tt, t.m_pp, t.m_rt, t.m_rp, t.m_tp]
    else:
        angles = plane.strike_1, plane.dip_1, plane.rake_1
        moment = _moment(event)
        if moment is None or any(map(math.isnan, angles)):
            raise ValueError(
                f"event {event.id} has no moment tensor, nor a nodal plane with a "
                "scalar moment or Mw"
            )
        tensor = tensor_from_planes(*angles, moment)
    return at_origin(
        event.origin,
        moment_tensor=tensor,
        source_time_function=shape,
        duration=duration,
    )


def as_sources(sources) -> list[Source]:
    """``sources`` (a `Source`, events, or a list of either) as a list of
    `Source`."""
    out = []
    for one in sources if isinstance(sources, list | tuple) else [sources]:
        out += [one] if isinstance(one, Source) else map(_event_source, events(one))
    if not out:
        raise ValueError("no sources given")
    return out
