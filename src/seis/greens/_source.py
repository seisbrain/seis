"""
Point sources for synthetic seismograms: `source()` and the conversion of
ObsPy events.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import obspy
from obspy.core.event import Event

from seis.citations import cite
from seis.core._mechanism import tensor_from_planes
from seis.source.core import seismic_moment

#: The named source time functions (``"step"`` and those with a duration).
SHAPES = ("step", "triangle", "boxcar", "brune")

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
        Depth (m, positive down).
    time : obspy.UTCDateTime
        Origin time (`UTCDateTime`): the start of the source time function.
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
    time: obspy.UTCDateTime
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
        from seis import greens

        src = greens.source(0.0, 0.0, 5000.0, "2020-01-01", moment_tensor=[1e15] * 6)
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
        raise ValueError(f"{name} must be finite")
    arr.flags.writeable = False
    return arr


def _finite(value, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, not {value!r}") from None
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, not {out}")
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
    Build a point source for `seis.greens.seismograms()`.

    Parameters
    ----------
    latitude, longitude : float
        Position (degrees).
    depth : float
        Depth (m, positive down from the model's top).
    time : obspy.UTCDateTime or str
        Origin time (`UTCDateTime`, or what it reads), where the source time
        function starts.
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
    import obspy
    from seis import greens

    src = greens.source(
        35.0, -117.0, 8000.0, obspy.UTCDateTime(2020, 1, 1),
        moment_tensor=[1e15, -1e15, 0.0, 0.0, 0.0, 0.0],
        source_time_function="triangle", duration=1.0,
    )
    ```
    """
    lat = _finite(latitude, "latitude")
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"latitude must be in [-90, 90], not {lat}")
    lon = _finite(longitude, "longitude")
    dep = _finite(depth, "depth")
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
        raise ValueError(f"sampling_rate must be positive, not {sr}")
    dur = None if duration is None else _finite(duration, "duration")
    if isinstance(stf, str):
        if stf not in SHAPES:
            raise ValueError(
                f"source_time_function must be one of {SHAPES} or an array, not {stf!r}"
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
        time=obspy.UTCDateTime(time),
        moment_tensor=mt,
        force=f,
        source_time_function=stf,
        duration=dur,
        sampling_rate=sr,
    )


def _moment_magnitude(event: Event) -> float | None:
    for m in (event.preferred_magnitude(), *event.magnitudes):
        if m is None or m.mag is None:
            continue
        if str(m.magnitude_type or "").lower().startswith("mw"):
            return float(m.mag)
    return None


def _own(event: Event, items, rid, what: str, kind: str):
    """The item of ``items`` (the event's origins or focal mechanisms)
    whose id is ``rid``, looked up in the event rather than in ObsPy's
    registry, which can resolve a stale copy or another event's object; an
    id naming none of them raises."""
    for item in items:
        if str(item.resource_id) == str(rid):
            return item
    raise ValueError(
        f"event {event.resource_id}: {what} {rid} names none of its {kind}"
    )


def _mechanism(event: Event):
    """An event's preferred, else first, focal mechanism, or None."""
    if event.preferred_focal_mechanism_id is not None:
        return _own(
            event,
            event.focal_mechanisms,
            event.preferred_focal_mechanism_id,
            "preferred_focal_mechanism_id",
            "focal mechanisms",
        )
    return event.focal_mechanisms[0] if event.focal_mechanisms else None


def event_origin(event: Event):
    """
    The origin of an ObsPy event as a source (conventions.qmd, Green's
    functions): the origin its moment tensor was computed at (the
    ``derived_origin_id`` of its preferred, else first, focal mechanism's
    moment tensor), else its preferred origin, else its last. Ids are looked
    up in the event: one naming none of its origins or mechanisms raises,
    as does an origin without a time, a position or a depth.
    """
    mt = getattr(_mechanism(event), "moment_tensor", None)
    if mt is not None and mt.derived_origin_id is not None:
        origin = _own(
            event,
            event.origins,
            mt.derived_origin_id,
            "the moment tensor's derived_origin_id",
            "origins",
        )
    elif event.preferred_origin_id is not None:
        origin = _own(
            event,
            event.origins,
            event.preferred_origin_id,
            "preferred_origin_id",
            "origins",
        )
    else:
        origin = event.origins[-1] if event.origins else None
    if origin is None or None in (
        origin.time,
        origin.latitude,
        origin.longitude,
        origin.depth,
    ):
        raise ValueError(
            f"event {event.resource_id} has no origin with a time, position and depth"
        )
    return origin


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


def is_centroid(origin) -> bool:
    """Whether an origin is a centroid (``origin_type="centroid"``), whose
    time is the centroid of the source time function (`centroid_delay()`)."""
    return str(origin.origin_type or "") == "centroid"


def event_source(event: Event) -> Source:
    """
    The source of an ObsPy event: at `event_origin()`, with its preferred
    (else first) focal mechanism's moment tensor, or its first nodal plane
    with the scalar moment or Mw. A triangle or box car source time
    function of the moment tensor is kept; otherwise a step. The function
    starts at the origin time, or, for a centroid (`is_centroid()`), half
    its duration before it.
    """
    name = str(event.resource_id)
    origin = event_origin(event)
    fm = _mechanism(event)
    if fm is None:
        raise ValueError(f"event {name} has no focal mechanism")
    mt = fm.moment_tensor
    kind, duration = "step", None
    if mt is not None and mt.source_time_function is not None:
        stf = mt.source_time_function
        if stf.duration and stf.type in ("triangle", "box car"):
            kind = "triangle" if stf.type == "triangle" else "boxcar"
            duration = float(stf.duration)
    if mt is not None and mt.tensor is not None:
        t = mt.tensor
        tensor = [t.m_rr, t.m_tt, t.m_pp, t.m_rt, t.m_rp, t.m_tp]
    else:
        planes = fm.nodal_planes
        plane = planes.nodal_plane_1 if planes is not None else None
        m0 = mt.scalar_moment if mt is not None else None
        if m0 is None:
            mw = _moment_magnitude(event)
            m0 = None if mw is None else float(seismic_moment(mw))
        if plane is None or m0 is None:
            raise ValueError(
                f"event {name} has no moment tensor, nor a nodal plane with a "
                "scalar moment or Mw"
            )
        tensor = tensor_from_planes(plane.strike, plane.dip, plane.rake, m0)
    src = source(
        origin.latitude,
        origin.longitude,
        origin.depth,
        origin.time,
        moment_tensor=tensor,
        source_time_function=kind,
        duration=duration,
    )
    if is_centroid(origin):
        src = src.replace(time=src.time - centroid_delay(src))
    return src


def as_sources(sources) -> list[Source]:
    """``sources`` (an Event, a `Source`, a Catalog or a list of either)
    as a list of `Source`."""
    if isinstance(sources, Source | Event):
        sources = [sources]
    out = []
    for s in sources:
        if isinstance(s, Source):
            out.append(s)
        elif isinstance(s, Event):
            out.append(event_source(s))
        else:
            raise TypeError(
                f"a source is an ObsPy Event or a seis.greens.source(), not "
                f"{type(s).__name__}"
            )
    if not out:
        raise ValueError("no sources given")
    return out
