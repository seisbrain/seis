"""
A plane through the events around each event of a catalog (the Rust crate
``seis-catalog``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis._seis import catalog as _catalog
from seis._seis import common
from seis.catalog._magnitudes import EVENT_PLANES, FAULT_PLANES, SETTINGS
from seis.citations import cite
from seis.core import geo
from seis.core import tables as T
from seis.core._checks import code_text, positive, require_columns
from seis.core._mechanism import mechanisms
from seis.core._params import check_settings, takes_settings
from seis.core._uncertainty import standard_deviation
from seis.core._warn import if_none, skip_events, warn_events
from seis.core.select import usable_origins
from seis.core.times import epoch_seconds
from seis.source.satsi import SETTINGS as SATSI
from seis.warnings import PoorFitWarning


def _location_errors(origins: pd.DataFrame, horizontal, depth) -> pd.DataFrame:
    """One standard deviation (m) of the location of each origin: the ellipse
    of its epicentre, and its depth. ``horizontal`` and ``depth`` are for
    origins without their own; what is not given is NaN."""

    def own(name: str, level: str, dimensions: int = 1) -> np.ndarray:
        value = standard_deviation(origins[name], origins[level], dimensions)
        return np.where((value > 0) & (value < np.inf), value, np.nan)

    large, small, circle = (
        own(f"{kind}horizontal_uncertainty", "confidence_level", 2)
        for kind in ("max_", "min_", "")
    )
    north, east = (
        geo.degrees_to_metres(own(f"{name}_uncertainty", f"{name}_confidence_level"))
        for name in ("latitude", "longitude")
    )
    east = east * np.cos(np.radians(origins["latitude"].to_numpy()))
    azimuth = origins["azimuth_max_horizontal_uncertainty"].to_numpy()
    zero = np.zeros(len(origins))
    ellipse = np.array([large, small, azimuth])
    for other in (
        [circle, circle, zero],
        [north, east, zero],
        [zero + horizontal, zero + horizontal, zero],
    ):
        ellipse = np.where(np.isnan(ellipse).any(axis=0), other, ellipse)
    vertical = own("depth_uncertainty", "depth_confidence_level")
    vertical = np.where(np.isnan(vertical), depth, vertical)
    names = ("major_error", "minor_error", "error_azimuth", "depth_error")
    return pd.DataFrame(dict(zip(names, (*ellipse, vertical), strict=True)))


def _located(catalog, horizontal_uncertainty, depth_uncertainty, *also: str):
    """The ids of the events with a hypocentre and location errors (and the
    columns ``also`` of their origins), in the order of the catalog, and the
    columns that the binding takes. The others are left out, with a warning, and
    another one names those whose depth was fixed."""
    otherwise = [
        np.nan if value is None else positive(name, value)
        for name, value in (
            ("horizontal_uncertainty", horizontal_uncertainty),
            ("depth_uncertainty", depth_uncertainty),
        )
    ]
    need = ("latitude", "longitude", "depth", *also)
    tables = T.given_tables(catalog, read_picks=False)
    origins, usable, _ = usable_origins(tables, need)
    if len(usable) and not usable.any():
        raise ValueError(f"no event has an origin with {', '.join(need)}")
    skip_events(f"without {', '.join(need)}", origins["event_id"][~usable])
    origins = origins[usable].reset_index(drop=True)
    columns = _location_errors(origins, *otherwise)
    known = columns.notna().all(axis=1)
    how = "give horizontal_uncertainty and depth_uncertainty (m, one sigma)"
    if len(known) and not known.any():
        raise ValueError(f"no event has location errors: {how}")
    skip_events(f"without location errors ({how})", origins["event_id"][~known])
    columns = columns.join(origins[["latitude", "longitude", "depth"]])[known]
    columns["time"] = epoch_seconds(origins["time"][known])
    arrays = {k: v.to_numpy(np.float64) for k, v in columns.items()}
    fixed = known & (origins["depth_type"] == "operator assigned")
    warn_events(
        PoorFitWarning,
        "whose depth was fixed (operator assigned): they lie on a level plane that "
        "is no fault, so leave them out",
        origins["event_id"][fixed].tolist(),
    )
    return origins["event_id"][known].astype("str").array, arrays


def _with_level(table: pd.DataFrame, params: dict) -> pd.DataFrame:
    """``table`` with the level of its ``normal_uncertainty``."""
    level = params.get("confidence_level", SETTINGS["confidence_level"])
    table.attrs["confidence_level"] = level
    return table


@cite("truttmann2023")
@takes_settings(EVENT_PLANES)
def event_planes(
    catalog,
    *,
    max_separation: float,
    max_time_separation: float = np.inf,
    min_events: int = 8,
    n_trials: int = 1000,
    seed: int = 0,
    horizontal_uncertainty: float | None = None,
    depth_uncertainty: float | None = None,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    The plane through the events around each event: on an active fault, its
    orientation there (Truttmann and others, 2023).

    All events are moved at random within their location errors ``n_trials``
    times. An event has a plane if at least 80 % of the trials gave one.

    Depth errors larger than the horizontal ones make the dip too steep where a
    fault ends within ``max_separation``, and ``normal_uncertainty`` doesn't
    show it.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Relocated events: any catalog, or a table of events. One counts with its
        preferred origin, else its last; one without a hypocentre or location errors is
        left out with a warning, as a neighbour too.
    max_separation : float
        The distance (m) from an event up to which others are its neighbours.
        The result depends on it more than on anything else: compare a few.
    max_time_separation : float, default inf
        The longest time (s) between an event and its neighbours.
    min_events : int, default 8
        The fewest events of a plane, the one it belongs to included: at least 4.
    n_trials : int, default 1000
        How often the events are moved: at least 3.
    seed : int, default 0
        Seed of the random numbers.
    horizontal_uncertainty, depth_uncertainty : float, optional
        One standard deviation (m) of the epicentre in any direction, and of
        the depth, for events without their own.
    settings : dict, optional
        The rarely used parameters, only those you change:

        - ``min_planarity``, default 5: How flat the events around one, or those of
          a fault, must be: the ratio of the middle to the smallest eigenvalue of
          the covariance of their positions.
        - ``confidence_level``, default 95: The part (%, above 1 and below 100) of
          the trials whose normals ``normal_uncertainty`` holds.

    Returns
    -------
    pandas.DataFrame
        One row per event that is not left out, in the order of the catalog:
        ``event_id``; ``strike`` and ``dip`` (degrees, right-hand rule) of the
        mean plane of the trials; ``normal_uncertainty``, the angle (degrees)
        around its normal that holds 95 % (``attrs["confidence_level"]``) of
        theirs; ``planarity``, the median
        ratio of the middle to the smallest eigenvalue of the covariance of the
        positions; ``n_events`` within ``max_separation``; and
        ``plane_fraction``, the part of the trials that gave a plane. An event
        without a plane has NaN but for the last two.

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd

    from seis import catalog

    # A fault that strikes north and dips 45 degrees to the east.
    north, east = np.random.default_rng(0).uniform(-300, 300, (2, 200))
    events = pd.DataFrame(
        {
            "latitude": north / 111_000,
            "longitude": east / 111_000,
            "depth": 5000 + east,
            "horizontal_uncertainty": 5.0,
            "depth_uncertainty": 10.0,
        }
    )
    planes = catalog.event_planes(events, max_separation=150)
    print(planes["dip"].median().round())  # 45.0
    ```

    More in the [guide](../user-guide/catalog.qmd#planes).
    """
    params = dict(
        max_time_separation=max_time_separation,
        min_events=min_events,
        n_trials=n_trials,
        seed=seed,
        **check_settings(settings, EVENT_PLANES),
    )
    _catalog.check_planes_params(max_separation, **params)
    timed = ("time",) if max_time_separation < np.inf else ()
    events, columns = _located(
        catalog, horizontal_uncertainty, depth_uncertainty, *timed
    )
    result = _catalog.event_planes(columns, max_separation, **params)
    table = pd.DataFrame({"event_id": events, **result})
    return _with_level(table, params)


class FaultPlanes(NamedTuple):
    """What `fault_planes()` finds."""

    #: A row for each plane.
    planes: pd.DataFrame
    #: A row for each event: which plane it is on.
    members: pd.DataFrame


@cite("sawaki2025", "campello2013", "hennig2007", "ouillon2008")
@takes_settings(FAULT_PLANES)
def fault_planes(
    catalog,
    *,
    max_neighbors: int = 50,
    max_separation: float = np.inf,
    min_events: int = 10,
    n_trials: int = 200,
    seed: int = 0,
    horizontal_uncertainty: float | None = None,
    depth_uncertainty: float | None = None,
    settings: Mapping | None = None,
) -> FaultPlanes:
    """
    The planes that the events lie on, and the events of each: the active
    faults, with their size (Sawaki and others, 2025).

    Events that are close, and have the same plane through the events around
    them, are one plane, if most trials with a random half of the events, moved
    within their location errors, find it again.

    Depth errors larger than the horizontal ones and than about a tenth of
    ``width`` make the dip too steep. From about a fifth on,
    ``normal_uncertainty`` mostly doesn't show it.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Relocated events: any catalog, or a table of events. One counts with its
        preferred origin, else its last; one without a hypocentre or location errors is
        left out with a warning.
    max_neighbors : int, default 50
        How many events give the orientation at one of them, the nearest ones
        and itself. Fewer follow smaller faults, more even out location errors.
    max_separation : float, default inf
        The longest distance (m) from an event to these.
    min_events : int, default 10
        The fewest events of a plane, at least 4. Take more if a fault comes in
        pieces.
    n_trials : int, default 200
        The number of trials: at least 3.
    seed : int, default 0
        Seed of the random numbers.
    horizontal_uncertainty, depth_uncertainty : float, optional
        One standard deviation (m) of the epicentre in any direction, and of
        the depth, for events without their own.
    settings : dict, optional
        The rarely used parameters, only those you change:

        - ``min_planarity``, default 5: How flat the events around one, or those of
          a fault, must be: the ratio of the middle to the smallest eigenvalue of
          the covariance of their positions.
        - ``confidence_level``, default 95: The part (%, above 1 and below 100) of
          the trials whose normals ``normal_uncertainty`` holds.
        - ``min_plane_fraction``, default 0.8: ``fault_planes``: the least part of
          the trials that found a plane.

    Returns
    -------
    planes : pandas.DataFrame
        One row per plane, the one with the most events first: ``plane_id``;
        ``latitude``, ``longitude`` and ``depth`` (m), the mean of its events;
        ``strike`` and ``dip`` (degrees, right-hand rule); ``length`` and
        ``width``, the sides (m) along strike and dip of the rectangle that
        events with this scatter fill evenly (√12 standard deviations; Ouillon
        and others, 2008); ``n_events``; ``planarity``, as of `event_planes()`;
        ``thickness``, the root mean square distance (m) of the events from it;
        ``normal_uncertainty``, the angle (degrees) around its normal that holds
        95 % (``attrs["confidence_level"]``) of those of the trials; and
        ``plane_fraction``, the part of the trials that found it.
    members : pandas.DataFrame
        One row per event that is not left out, in the order of the catalog:
        ``event_id``, ``plane_id`` (-1 for none) and ``membership``, the part of
        the trials with the plane and the event that had it on the plane.

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd

    from seis import catalog

    # Two faults strike north. One is vertical, the other dips 45 degrees.
    a, b = np.random.default_rng(0).uniform(-300, 300, (2, 400))
    slope = np.arange(400) < 200
    events = pd.DataFrame(
        {
            "latitude": a / 111_000,
            "longitude": np.where(slope, b, 1000) / 111_000,
            "depth": 5000 + b,
            "horizontal_uncertainty": 5.0,
            "depth_uncertainty": 10.0,
        }
    )
    found = catalog.fault_planes(events)
    print(found.planes["n_events"].tolist())  # [200, 200]
    ```

    More in the [guide](../user-guide/catalog.qmd#faults).
    """
    params = dict(
        max_neighbors=max_neighbors,
        max_separation=max_separation,
        min_events=min_events,
        n_trials=n_trials,
        seed=seed,
        **check_settings(settings, FAULT_PLANES),
    )
    _catalog.check_faults_params(**params)
    events, columns = _located(catalog, horizontal_uncertainty, depth_uncertainty)
    result = _catalog.fault_planes(columns, **params)
    members = pd.DataFrame(
        {"event_id": events, **{k: result.pop(k) for k in ("plane_id", "membership")}}
    )
    planes = pd.DataFrame({"plane_id": np.arange(len(result["strike"])), **result})
    return FaultPlanes(_with_level(planes, params), members)


@cite("vavrycuk2014")
def compare_planes(planes: pd.DataFrame, catalog, *, stress=None) -> pd.DataFrame:
    """
    Planes from the locations of events against the focal mechanisms of these
    events, and against the stress.

    Parameters
    ----------
    planes : pandas.DataFrame
        A table with ``event_id``, ``strike`` and ``dip`` (degrees, right-hand
        rule; NaN is no plane): the result of `event_planes()`, or
        ``members.merge(planes, on="plane_id")`` of `fault_planes()`.
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        The focal mechanisms: of each event the preferred, else the first. An
        event without one is named in a warning. Without ``stress`` one event at
        least must have both.
    stress : dict or pandas.Series, optional
        The ``stress`` of `seis.source.satsi.stress_tensor()`, or a row of that
        of `seis.source.satsi.stress_field()`. Only the tensor is read.

    Returns
    -------
    pandas.DataFrame
        ``planes`` with more columns, NaN where the plane or the mechanism is
        missing: ``nodal_plane``, the nodal plane (1 or 2) nearer to the plane;
        ``mechanism_angle``, the angle (degrees) between the two; and with
        ``stress`` the ``instability``, how close the plane is to failure in it,
        from 0 to 1, the plane that fails first (Vavryčuk, 2014).

    Examples
    --------
    ```python
    import pandas as pd

    from seis import catalog

    planes = pd.DataFrame({"event_id": ["a"], "strike": [32.0], "dip": [60.0]})
    mechanisms = {
        "events": pd.DataFrame({"event_id": ["a"]}),
        "focal_mechanisms": pd.DataFrame(
            {"event_id": ["a"], "strike_1": [210.0], "dip_1": [30.0], "rake_1": [90.0]}
        ),
    }
    compared = catalog.compare_planes(planes, mechanisms)
    print(compared["nodal_plane"][0])  # 2.0
    ```

    More in the [guide](../user-guide/catalog.qmd#mechanisms).
    """
    require_columns(planes, ("event_id", "strike", "dip"), "planes")
    tensor = None if stress is None else _tensor(stress)
    strike, dip = (planes[name].to_numpy(np.float64) for name in ("strike", "dip"))
    if np.isinf(strike).any():
        raise ValueError("strike: must be finite, or NaN for no plane")
    if ((dip < 0) | (dip > 90)).any():
        raise ValueError("dip: must be from 0 to 90 degrees, or NaN for no plane")
    ids = code_text(planes["event_id"], "planes.event_id")
    of_event = mechanisms(catalog).set_index("event_id").reindex(ids)
    given = [of_event[name].to_numpy(np.float64) for name in ("strike", "dip", "rake")]
    other = common.auxiliary_plane(*given)
    normal = _normals(strike, dip)
    to_given, to_other = (_angles(normal, _normals(*x[:2])) for x in (given, other))
    angle = np.minimum(to_given, to_other)
    if not len(planes):
        if_none(planes, "planes: there are none")
    elif tensor is None and np.isnan(angle).all():
        raise ValueError(
            "no event has both a plane and a focal mechanism in the catalog (the "
            "event_id of both must be the same)"
        )
    which = of_event["nodal_plane"].to_numpy(np.float64)
    which = np.where(to_other < to_given, 3 - which, which)
    which[np.isnan(angle)] = np.nan
    out = planes.assign(nodal_plane=which, mechanism_angle=angle)
    if tensor is not None:
        out["instability"] = _instability(normal, tensor)
    return out


def _tensor(stress) -> np.ndarray:
    """The tensor ``[rr, tt, pp, rt, rp, tp]`` of a stress of
    `seis.source.satsi`."""
    names = [f"tensor_{x}" for x in ("rr", "tt", "pp", "rt", "rp", "tp")]
    if isinstance(stress, Mapping | pd.Series):
        if "tensor" in stress:
            return np.asarray(stress["tensor"], np.float64)
        if all(name in stress for name in names):
            return np.array([stress[name] for name in names], np.float64)
    raise ValueError(
        "stress: must be the stress of satsi.stress_tensor() or one row of that "
        f"of satsi.stress_field(), got {type(stress).__name__}"
    )


def _normals(strike, dip) -> np.ndarray:
    """The unit normals (up, south, east) of planes, of shape ``(n, 3)``."""
    strike, dip = (np.radians(np.asarray(x, np.float64)) for x in (strike, dip))
    level = np.sin(dip)
    return np.stack(
        [np.cos(dip), level * np.sin(strike), level * np.cos(strike)], axis=1
    )


def _angles(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The angles (degrees) between planes given by their normals."""
    sine = np.linalg.norm(np.cross(one, other), axis=1)
    return np.degrees(np.arctan2(sine, np.abs(np.sum(one * other, axis=1))))


def _instability(normal: np.ndarray, tensor) -> np.ndarray:
    """Vavryčuk's equation 16 for planes in a stress ``[rr, tt, pp, rt, rp,
    tp]``, tension positive."""
    if np.isnan(tensor).any():
        return np.full(len(normal), np.nan)
    rr, tt, pp, rt, rp, tp = tensor
    matrix = np.array([[rr, rt, rp], [rt, tt, tp], [rp, tp, pp]])
    traction = normal @ matrix
    along = np.einsum("ij,ij->i", traction, normal)
    shear = np.linalg.norm(traction - along[:, None] * normal, axis=1)
    s1, _, s3 = np.linalg.eigvalsh(matrix)
    relief = along - s1
    friction = np.array(SATSI["friction"])[:, None]
    least_stable = 0.5 * (s3 - s1) * (friction + np.hypot(friction, 1.0))
    return np.median((shear + friction * relief) / least_stable, axis=0)
