"""
A plane through the events around each event of a catalog (the Rust crate
``seis-catalog``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis._seis import catalog as _catalog
from seis.catalog._magnitudes import DEFAULTS, _skip
from seis.citations import cite
from seis.core import geo
from seis.core import tables as T
from seis.core._uncertainty import standard_deviation
from seis.core.select import usable_origins
from seis.core.times import epoch_seconds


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
        ``normal_uncertainty`` holds (default 95).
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
    otherwise = {
        "horizontal_uncertainty": horizontal_uncertainty,
        "depth_uncertainty": depth_uncertainty,
    }
    for name, value in otherwise.items():
        if value is not None and not 0 <= value < np.inf:
            raise ValueError(f"{name}: must be finite and not negative (got {value})")
    origins, usable, _ = usable_origins(T.to_tables(catalog, read_picks=False))
    _skip("without a hypocentre or an origin time", origins["event_id"][~usable])
    origins = origins[usable].reset_index(drop=True)
    columns = _location_errors(
        origins, *(np.nan if v is None else v for v in otherwise.values())
    )
    known = columns.notna().all(axis=1)
    how = "give horizontal_uncertainty and depth_uncertainty (m, one sigma)"
    if len(origins) and not known.any():
        raise ValueError(f"no event has location errors: {how}")
    _skip(f"without location errors ({how})", origins["event_id"][~known])
    columns = columns.join(origins[["latitude", "longitude", "depth"]])[known]
    columns["time"] = epoch_seconds(origins["time"][known])
    arrays = {k: v.to_numpy(np.float64) for k, v in columns.items()}
    result = _catalog.event_planes(arrays, max_separation, **params)
    table = pd.DataFrame({"event_id": origins["event_id"][known].array, **result})
    level = DEFAULTS["event_planes"].value("confidence_level", confidence_level)
    table.attrs["confidence_level"] = level
    return table
