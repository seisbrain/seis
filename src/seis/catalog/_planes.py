"""
A plane through the events around each event of a catalog (the Rust crate
``seis-catalog``).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from seis._seis import catalog as _catalog
from seis._seis import common
from seis.catalog._magnitudes import DEFAULTS
from seis.citations import cite
from seis.core import geo
from seis.core import tables as T
from seis.core._checks import not_negative
from seis.core._fixed_depths import repeated_depths
from seis.core._mechanism import mechanisms
from seis.core._uncertainty import standard_deviation
from seis.core._warn import skip_events, warn, warn_events
from seis.core.select import usable_origins
from seis.core.times import epoch_seconds
from seis.source.satsi import DEFAULTS as SATSI
from seis.warnings import FitFailedWarning, PoorFitWarning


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


def _warn_of_fixed_depths(depth: np.ndarray) -> None:
    """Warn if many events have one depth, unless about as many have the next
    one above or below: then the depths are only rounded."""
    fixed = depth[repeated_depths(depth)]
    if len(fixed):
        at = " or ".join(f"{z:g}" for z in np.unique(fixed))
        warn(
            PoorFitWarning,
            f"{len(fixed)} of {len(depth)} events have a depth of exactly {at} m, "
            "as if it was fixed: they lie on a level plane that is no fault, so leave "
            "them out",
        )


def _warn_of_left_out(events: np.ndarray, fraction: np.ndarray, least: float) -> None:
    """Warn of the groups of events that too few trials found again for a plane,
    if at least half of them did: a cloud without any fault has others."""
    groups = [
        f"{n} events ({part:.3g})"
        for n, part in zip(events, fraction, strict=True)
        if part >= 0.5
    ]
    warn_events(
        FitFailedWarning,
        f"left out, as fewer trials than min_plane_fraction ({least:g}) found them "
        "again",
        groups,
        noun="group(s) of events",
        count=len(groups),
    )


def _located(catalog, horizontal_uncertainty, depth_uncertainty):
    """The ids of the events with a hypocentre, an origin time and location
    errors, in the order of the catalog, and the columns that the binding
    takes. The others are left out, with a warning, and another one tells of
    depths that were fixed."""
    otherwise = {
        "horizontal_uncertainty": horizontal_uncertainty,
        "depth_uncertainty": depth_uncertainty,
    }
    for name, value in otherwise.items():
        if value is not None:
            not_negative(name, value)
    origins, usable, _ = usable_origins(T.to_tables(catalog, read_picks=False))
    skip_events("without a hypocentre or an origin time", origins["event_id"][~usable])
    origins = origins[usable].reset_index(drop=True)
    columns = _location_errors(
        origins, *(np.nan if v is None else v for v in otherwise.values())
    )
    known = columns.notna().all(axis=1)
    how = "give horizontal_uncertainty and depth_uncertainty (m, one sigma)"
    if len(origins) and not known.any():
        raise ValueError(f"no event has location errors: {how}")
    skip_events(f"without location errors ({how})", origins["event_id"][~known])
    columns = columns.join(origins[["latitude", "longitude", "depth"]])[known]
    columns["time"] = epoch_seconds(origins["time"][known])
    arrays = {k: v.to_numpy(np.float64) for k, v in columns.items()}
    _warn_of_fixed_depths(arrays["depth"])
    return origins["event_id"][known].array, arrays


@cite("truttmann2023")
def event_planes(
    catalog,
    max_separation: float,
    *,
    max_time_difference: float | None = None,
    min_events: int | None = None,
    min_planarity: float | None = None,
    n_trials: int | None = None,
    seed: int | None = None,
    confidence_level: float | None = None,
    horizontal_uncertainty: float | None = None,
    depth_uncertainty: float | None = None,
) -> pd.DataFrame:
    """
    The plane through the events around each event, by the method of
    Truttmann and others (2023): on an active fault, its orientation there.

    All events are moved at random within their location errors, and a plane
    is fitted to those up to ``max_separation`` from each one. This is repeated
    ``n_trials`` times. An event has a plane if at least 80 % of the samples
    gave one, and it is the mean of theirs.

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog
        Anything `seis.core.to_tables()` reads. Take relocated events: with
        errors as large as the faults, no plane is found. An event counts with
        its preferred origin, else its last.
    max_separation : float
        The distance (m) from an event up to which others are its neighbours.
        The result depends on it more than on anything else, so compare a few.
    max_time_difference : float, optional
        The longest time (s) between an event and its neighbours (default
        ``inf``, no limit).
    min_events : int, optional
        The fewest events a plane goes through, the one it belongs to
        included (default 8, at least 4; see the notes).
    min_planarity : float, optional
        How flat the events around one must be (default 5): the ratio of the
        middle to the smallest eigenvalue of the covariance of their
        positions.
    n_trials : int, optional
        How often the events are moved (default 1000).
    seed : int, optional
        Seed of the random numbers (default 0). They are drawn for one event
        after the other, so leaving out or adding one changes those of all
        events after it.
    confidence_level : float, optional
        The percentage of the normals of the samples that
        ``normal_uncertainty`` holds, above 0 and below 100 (default 95).
    horizontal_uncertainty, depth_uncertainty : float, optional
        One standard deviation (m) of the epicentre in any direction, and of
        the depth, for events without their own. 0 is an exact location.

    Returns
    -------
    pandas.DataFrame
        One row per event that is not left out, in the order of the catalog:

        - ``event_id``.
        - ``strike``, ``dip``: the mean plane (degrees, right-hand rule).
        - ``normal_uncertainty``: the angle (degrees) around the normal of
          this plane that holds ``confidence_level`` % of the normals of the
          samples that gave a plane.
        - ``planarity``: the ratio that ``min_planarity`` limits, the median
          of these samples.
        - ``n_events``: the events up to ``max_separation`` away at the
          positions of the catalog, its own included.
        - ``plane_fraction``: the part of the samples that gave a plane.

        An event without a plane has NaN but for ``n_events`` and
        ``plane_fraction``, which tell why. ``attrs["confidence_level"]`` of
        the table is the level.

    Raises
    ------
    ValueError
        If no event has location errors and the keywords for them are not
        given.

    Warns
    -----
    EventSkippedWarning
        For events without a hypocentre, an origin time or location errors.
        They are left out, as neighbours too.
    PoorFitWarning
        If many events have exactly the same depth, as depths that were fixed
        have. Their planes are level, and no faults.

    Notes
    -----
    **Location errors** decide what is a plane: its events must spread wider
    than the mean error of the catalog in two directions. The errors are the
    uncertainties of each origin, at their confidence levels: the horizontal
    ellipse, else the horizontal uncertainty, else those of latitude and
    longitude; and that of the depth. Many relocated catalogs have none, such
    as those of `seis.locate.hypodd.relocate()` for more than 50 events. State
    them with ``horizontal_uncertainty`` and ``depth_uncertainty``.

    **The number of events.** A few events can be close to a plane by chance.
    The paper takes 5. In a cloud of events without any fault, with errors of
    2 m (4 m in depth) and a distance of 150 m, up to 14 % of the events then
    have a plane, but up to 2.5 % with 8. In return, 8 loses sparse faults: of
    the 314 events of the paper's sequence at St. Léonard, 233 have a plane
    with 5 and 202 with 8.

    **Strike and dip** mislead where a plane is nearly horizontal or vertical.
    Within about a degree of the horizontal any strike fits. Near the
    vertical, the strike turns by 180 degrees as the dip changes sides.
    ``normal_uncertainty`` is an angle in space and has neither problem.

    **The uncertainty** is the spread of the samples that gave a plane. It is
    as good as the location errors, and covers nothing else. On made-up faults
    whose events were located with these errors, the angle for 95 % held the
    true normal for 94 to 99 % of the events, but for 67 % with errors that
    were stated half as large as they were.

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
            "event_id": [f"event {i}" for i in range(200)],
            "time": pd.date_range("2024-01-01", periods=200, freq="h"),
            "latitude": north / 111_000,
            "longitude": east / 111_000,
            "depth": 5000 + east,
        }
    )
    planes = catalog.event_planes(
        {"events": events}, 150, horizontal_uncertainty=5, depth_uncertainty=10
    )
    print(planes["dip"].median().round())  # 45.0
    ```
    """
    params = DEFAULTS["event_planes"].collect(locals())
    _catalog.check_planes_params(max_separation, **params)
    events, columns = _located(catalog, horizontal_uncertainty, depth_uncertainty)
    result = _catalog.event_planes(columns, max_separation, **params)
    table = pd.DataFrame({"event_id": events, **result})
    level = DEFAULTS["event_planes"].value("confidence_level", confidence_level)
    table.attrs["confidence_level"] = level
    return table


@cite("sawaki2025", "campello2013", "hennig2007")
def fault_planes(
    catalog,
    *,
    max_neighbors: int | None = None,
    max_separation: float | None = None,
    min_events: int | None = None,
    min_planarity: float | None = None,
    n_trials: int | None = None,
    min_plane_fraction: float | None = None,
    seed: int | None = None,
    confidence_level: float | None = None,
    horizontal_uncertainty: float | None = None,
    depth_uncertainty: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The planes that the events lie on, and the events of each, by the method
    of Sawaki and others (2025): the active faults, with their size.

    Two events are close if their places are, and if the planes through the
    events around each of them have the same orientation. Groups of close
    events (Campello and others 2013) are the planes. ``n_trials`` times this
    is done again with a random half of the events, moved within their
    location errors, and only planes that come back in most of these trials
    (``min_plane_fraction``) are returned.

    `event_planes()` gives the orientation at each event instead, within a
    distance that you choose.

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog
        Anything `seis.core.to_tables()` reads. Take relocated events. An
        event counts with its preferred origin, else its last.
    max_neighbors : int, optional
        How many events give the orientation at one of them, its own included
        (default 50): the nearest ones. Fewer follow smaller faults, and more
        even out the errors of location.
    max_separation : float, optional
        The longest distance (m) from an event to these. By default there is
        no limit.
    min_events : int, optional
        The fewest events of a plane (default 10, at least 4), which are enough
        only for a fault that is alone (see the notes). Groups this small can
        split off a larger one, so take more if a fault comes in pieces.
    min_planarity : float, optional
        How flat the events of a plane must be (default 5): the ratio of the
        middle to the smallest eigenvalue of the covariance of their
        positions.
    n_trials : int, optional
        The number of trials (default 200).
    min_plane_fraction : float, optional
        The part of the trials that must find a plane again (default 0.8,
        above 0 and at most 1). Lower it to see the planes that a warning says
        were left out (see the notes).
    seed : int, optional
        Seed of the random numbers (default 0). They decide how sure a plane
        is, so one with about ``min_plane_fraction`` can come or go with the
        seed. More trials make that rarer. The order of the events changes
        nothing.
    confidence_level : float, optional
        The percentage of the normals of the trials that
        ``normal_uncertainty`` holds, above 0 and below 100 (default 95).
    horizontal_uncertainty, depth_uncertainty : float, optional
        One standard deviation (m) of the epicentre in any direction, and of
        the depth, for events without their own. 0 is an exact location.

    Returns
    -------
    planes : pandas.DataFrame
        One row per plane, the one with the most events first:

        - ``plane_id``: 0, 1, ...
        - ``latitude``, ``longitude``, ``depth`` (m): the centre of the
          rectangle on the plane that holds its events.
        - ``strike``, ``dip``: degrees, right-hand rule.
        - ``length``, ``width``: the sides of the rectangle (m) along the
          strike and along the dip.
        - ``n_events``: the number of events on it.
        - ``planarity``: the ratio that ``min_planarity`` limits.
        - ``thickness``: how far its events are from it (m, root mean square).
        - ``normal_uncertainty``: the angle (degrees) around the normal of the
          plane that holds ``confidence_level`` % of its normals in the trials
          that found it.
        - ``plane_fraction``: the part of the trials that found it.

        ``attrs["confidence_level"]`` of the table is the level.
    members : pandas.DataFrame
        One row per event that is not left out, in the order of the catalog:

        - ``event_id``.
        - ``plane_id``: the plane it is on, -1 for none.
        - ``membership``: how sure this is, the part of the trials that found
          the plane with this event on it, of those that had both. NaN for an
          event on no plane.

    Raises
    ------
    ValueError
        If no event has location errors and the keywords for them are not
        given.

    Warns
    -----
    EventSkippedWarning
        For events without a hypocentre, an origin time or location errors.
        They are left out.
    PoorFitWarning
        If many events have exactly the same depth, as depths that were fixed
        have. They lie on a level plane that is no fault. Depths rounded to 1 km
        do the same where all events are within a few km of depth.
    FitFailedWarning
        For groups of events that are left out, as at least half of the trials
        but fewer than ``min_plane_fraction`` found them again.

    Notes
    -----
    **Scattered events** near a fault are not counted to it: those at less than
    a third of the density that half of its events have. A few that are close to
    the fault by chance stay. In made-up catalogs of 510 events on three faults
    with 60 scattered ones, the ``length`` was typically 2 % too large and the
    ``width`` 10 %.

    **One fault alone.** All events are one plane if they are flat together,
    and no farther from it than the events around each one are from theirs.
    Those at less than half the density of most are left out as scattered.

    **What it misses.** A fault that is not returned can still be there. In
    made-up catalogs of three faults that often cross, 76 % of the faults were
    found with location errors of 50 m, and 39 % with 200 m. Two faults that
    are closer to each other than their events are, or that cross at less than
    about 30 degrees, can come as one plane between them. If a fault zone is
    so thick that the ``max_neighbors`` events around one have no plane, it is
    not found: take more of them.

    **What is left out.** A warning names the groups of events that at least
    half of the trials found, but fewer than ``min_plane_fraction``. In made-up
    catalogs of several faults most of them were faults. A lower
    ``min_plane_fraction`` returns them, but at 0.5 a random cloud of 500
    events had a plane in 27 % of the cases. Groups that fewer than half of
    the trials found are not named, and can be faults too.

    **A zone, not a fault.** Compare ``thickness`` with the location errors. If
    it is several times larger, the plane goes through a zone of several
    faults or a bent one, however high its ``plane_fraction``. `event_planes()`
    says more about these.

    **Small faults.** Around an event of a fault with fewer events than
    ``max_neighbors``, the nearest ones are also on other faults, and spoil the
    orientation. In made-up catalogs, a fault beside three larger ones needed
    60 events to be found in at least 80 % of the cases, and 25 with a
    ``max_neighbors`` of 20. With a ``max_separation`` shorter than the way to
    the other faults, 15 were enough, and 10 for a fault alone in its catalog.

    **Location errors** are read as `event_planes()` reads them.

    **How sure.** A trial finds a plane if more than half of the events of
    both are in both (Hennig 2007). In made-up catalogs
    ``normal_uncertainty`` held the true normal for 96 to 100 % of the planes,
    and 97 % of the events with a ``membership`` of at least 0.95 were on that
    fault, but only half to two thirds of those below 0.6.

    **The rectangle** holds all events of the plane. Where these thin out
    towards the ends, it stops where they are about nine times sparser than on
    most of the fault.

    **Many events.** The time of a trial grows with the square of their
    number: 10,000 events take about 10 s on 8 threads, and 30,000 half a
    minute. The memory does not.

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
            "event_id": [f"event {i}" for i in range(400)],
            "time": pd.date_range("2024-01-01", periods=400, freq="h"),
            "latitude": a / 111_000,
            "longitude": np.where(slope, b, 1000) / 111_000,
            "depth": 5000 + b,
        }
    )
    planes, members = catalog.fault_planes(
        {"events": events}, horizontal_uncertainty=5, depth_uncertainty=10
    )
    print(planes["n_events"].tolist())  # [200, 200]
    ```
    """
    params = DEFAULTS["fault_planes"].collect(locals())
    _catalog.check_faults_params(**params)
    events, columns = _located(catalog, horizontal_uncertainty, depth_uncertainty)
    result = _catalog.fault_planes(columns, **params)
    least = DEFAULTS["fault_planes"].value("min_plane_fraction", min_plane_fraction)
    _warn_of_left_out(
        result.pop("left_out_events"), result.pop("left_out_fraction"), least
    )
    members = pd.DataFrame(
        {"event_id": events, **{k: result.pop(k) for k in ("plane_id", "membership")}}
    )
    planes = pd.DataFrame({"plane_id": np.arange(len(result["strike"])), **result})
    level = DEFAULTS["fault_planes"].value("confidence_level", confidence_level)
    planes.attrs["confidence_level"] = level
    return planes, members


@cite("vavrycuk2014")
def compare_planes(planes: pd.DataFrame, catalog, *, stress=None) -> pd.DataFrame:
    """
    Planes from the locations of events against the focal mechanisms of these
    events, and against the stress.

    Parameters
    ----------
    planes : pandas.DataFrame
        A table with ``event_id``, ``strike`` and ``dip`` (degrees, right-hand
        rule): the result of `event_planes()`, or that of `fault_planes()`
        with its two tables merged (``members.merge(planes, on="plane_id")``).
        NaN is no plane.
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog
        The focal mechanisms: of each event the preferred, else the first, as
        in `seis.source.satsi`.
    stress : dict or pandas.Series, optional
        The stress: the first result of `seis.source.satsi.stress_tensor()`, or
        a row of that of `seis.source.satsi.stress_field()`, such as
        ``stress.iloc[0]``. Only the tensor is read.

    Returns
    -------
    pandas.DataFrame
        ``planes`` with more columns, NaN where the plane or the mechanism is
        missing:

        - ``nodal_plane``: the nodal plane (1 or 2) nearer to the plane, which
          is more likely the one that slipped.
        - ``mechanism_angle``: the angle (degrees) between the two.
        - ``instability``: with ``stress`` only, how close the plane is to
          failure in it, from 0 to 1, the plane that fails first (Vavryčuk
          2014). It is the median over the friction coefficients that
          `seis.source.satsi` has as its default. NaN in a stress that the
          mechanisms did not determine.

    Raises
    ------
    ValueError
        If a strike of ``planes`` is infinite, or a dip is not from 0 to 90, or
        ``stress`` has no tensor.

    Warns
    -----
    EventSkippedWarning
        For events of ``catalog`` without a focal mechanism.

    Notes
    -----
    **By chance** a plane is up to 10 degrees from the nearer of two nodal
    planes in 3 % of the cases, 20 degrees in 12 % and 30 degrees in 27 %.
    Weigh ``mechanism_angle`` against these, against ``normal_uncertainty``,
    and against the uncertainty of the mechanism.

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
    """
    tensor = None if stress is None else _tensor(stress)
    strike, dip = (planes[name].to_numpy(np.float64) for name in ("strike", "dip"))
    if np.isinf(strike).any():
        raise ValueError("strike: must be finite, or NaN for no plane")
    if ((dip < 0) | (dip > 90)).any():
        raise ValueError("dip: must be from 0 to 90 degrees, or NaN for no plane")
    of_event = mechanisms(catalog).set_index("event_id").reindex(planes["event_id"])
    given = [of_event[name].to_numpy(np.float64) for name in ("strike", "dip", "rake")]
    other = common.auxiliary_plane(*given)
    normal = _normals(strike, dip)
    to_given, to_other = (_angles(normal, _normals(*x[:2])) for x in (given, other))
    angle = np.minimum(to_given, to_other)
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
        "stress: must be the first result of satsi.stress_tensor() or one row of that "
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
