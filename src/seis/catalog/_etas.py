"""
The ETAS model of background events and their aftershocks (the Rust crate
``seis-catalog``): fitted to a catalog, and random catalogs of it.
"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import blake2b
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis._seis import catalog as _catalog
from seis.catalog._decluster import _events
from seis.catalog._magnitudes import warn_cut
from seis.citations import cite
from seis.core import tables as T
from seis.core._params import compiled_names
from seis.core._warn import search_stopped, warn
from seis.core.select import reference_origins
from seis.core.times import epoch_seconds, from_seconds
from seis.warnings import PoorFitWarning

#: The largest ``tau``, in lengths of the catalog, that says nothing about a fit.
#: That of a good one can be several times as long as the catalog, as far as one
#: too short to see the end of the aftershocks can tell.
_MAX_TAU = 10.0


def _corners(region) -> list[list[float]]:
    """The corners of ``region`` as the binding takes them."""
    corners = np.asarray(region, dtype=np.float64)
    if corners.ndim != 2 or corners.shape[1] != 2:
        raise ValueError(
            "region: must be a sequence of corners, each a latitude and a longitude"
        )
    return corners.tolist()


class EtasFit(NamedTuple):
    """What `fit_etas()` finds."""

    #: A row for each parameter of the model.
    parameters: pd.DataFrame
    #: A row for each event used: background or triggered.
    events: pd.DataFrame


@cite("ogata1998", "zhuang2002", "mizrahi2021")
@compiled_names(start="time_min", end="time_max")
def fit_etas(
    catalog,
    completeness_magnitude: float,
    region,
    *,
    time_min=None,
    time_max=None,
    magnitude_bin: float = 0.1,
) -> EtasFit:
    r"""
    Fit the ETAS model to a catalog: background events, and the aftershocks
    that every event can have, aftershocks too (Ogata, 1998).

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Any catalog, or a table of events. An event counts with its preferred origin and
        magnitude, else its last; one without a magnitude, an origin time or an
        epicentre is left out with a warning.
    completeness_magnitude : float
        The magnitude from which the catalog has every event, such as
        `seis.catalog.completeness_magnitude()` gives. It is the centre of a
        bin: events from half a bin below it count, smaller ones are left out.
    region : sequence of (float, float)
        The corners (latitude, longitude; degrees) of the polygon in which
        the model explains the events, with longitudes beyond 180 across the
        antimeridian. Events outside it count as triggers only, so give the
        catalog a margin around it.
    time_min, time_max : datetime-like, optional
        The first and the last time of the events to explain, by default
        those of all events of the catalog, also of the small ones and those
        without a magnitude. Earlier events count as triggers only.
    magnitude_bin : float, default 0.1
        The width of the bins to which the magnitudes are rounded; 0 for
        magnitudes that are not.

    Returns
    -------
    parameters : pandas.DataFrame
        One row per parameter: its name (``parameter``), ``value``, one
        standard deviation (``uncertainty``), the 95 % interval (``lower``
        to ``upper``) and the ``resolution``: the part of the value that
        comes from the catalog, 1, and not from what is assumed before the
        fit, 0. They are ``background_rate`` (events per day in the region),
        ``k``, ``alpha``, ``c`` (s), ``p``, ``tau`` (s), ``d`` (m²), ``gamma``,
        ``q``, ``b_value``, ``reference_magnitude`` and ``branching_ratio``, which
        the guide explains. ``attrs`` has the ``area`` (m²) of the region,
        whether the fit ``converged``, and the ``confidence_level`` (95).
    events : pandas.DataFrame
        One row per event used, in the order of the catalog: ``event_id``;
        ``background_probability``, that it is a background event, NaN for one
        that counts as a trigger only; ``parent_event_id`` and
        ``parent_probability``, the event that most probably triggered it;
        ``n_aftershocks``, its direct aftershocks in the catalog; and
        ``expected_aftershocks``, those that the model gives an event of its
        magnitude, place and time.

    Warns
    -----
    PoorFitWarning
        If the fit stopped before its best parameters, or has signs of a region
        that the seismicity does not fill, or of missing events. Do not trust
        forecasts from such a fit.
    RiskySettingWarning
        If the catalog was cut at its completeness magnitude and has finer
        magnitudes than the bins: half of the lowest bin is missing, ``b_value``
        is too small and ``branching_ratio`` too large. Give the rounding of the
        magnitudes as ``magnitude_bin``, or a completeness magnitude one bin
        higher.

    Examples
    --------
    ```python
    from seis import catalog

    region = [(34, -119), (34, -115), (37, -115), (37, -119)]
    model = {
        "background_rate": 0.2, "k": 0.2, "alpha": 1.5, "c": 600, "p": 1.1,
        "tau": 1e8, "d": 1e6, "gamma": 1.2, "q": 1.7, "b_value": 1.0,
        "reference_magnitude": 2.95,
    }  # fmt: skip
    made = catalog.simulate_etas(model, region, "2010-01-01", "2020-01-01")
    fit = catalog.fit_etas(made.catalog, 3.0, region)
    print(fit.parameters.round(3))
    ```

    More in the [guide](../user-guide/catalog.qmd#etas).
    """
    params = {"magnitude_bin": magnitude_bin}
    _catalog.check_params(**params)
    corners = _corners(region)
    tables = T.to_tables(catalog, read_picks=False)
    if not len(tables.events):
        raise ValueError("catalog: it has no events")
    times = reference_origins(tables)["time"]
    first = times.min() if time_min is None else time_min
    last = times.max() if time_max is None else time_max
    params["start"] = float(epoch_seconds(first))
    params["end"] = float(epoch_seconds(last))
    ids, columns = _events(tables)
    found = _catalog.fit_etas(*columns, completeness_magnitude, corners, **params)
    if not found["converged"]:
        what = "a region that the seismicity fills, or more events"
        search_stopped("parameters", what)
    names = ("parameter", "value", "uncertainty", "lower", "upper", "resolution")
    parameters = pd.DataFrame(found["parameters"], columns=names)
    value = dict(zip(parameters["parameter"], parameters["value"], strict=True))
    _judge(value, params["end"] - params["start"])
    lowest = value["reference_magnitude"] + magnitude_bin / 2
    target = ~np.isnan(found["background_probability"])
    warn_cut(columns[-1][found["event"][target]], lowest, magnitude_bin)
    parameters.attrs = {
        "area": found["area"],
        "converged": found["converged"],
        "confidence_level": 95.0,
    }
    events = pd.DataFrame(
        {
            "event_id": ids[found["event"]],
            "background_probability": found["background_probability"],
            "parent_event_id": ids.array.take(found["parent"], allow_fill=True),
            "parent_probability": found["parent_probability"],
            "n_aftershocks": found["n_aftershocks"],
            "expected_aftershocks": found["expected_aftershocks"],
        }
    )
    return EtasFit(parameters, events)


def _judge(value: dict[str, float], duration: float) -> None:
    """Warn of parameters that a wrong region or completeness magnitude gives,
    from a catalog of ``duration`` (s)."""
    signs = []
    if value["branching_ratio"] >= 1.0:
        signs.append(f"a branching_ratio of {value['branching_ratio']:.2g}")
    if value["tau"] > _MAX_TAU * duration:
        times = value["tau"] / duration
        signs.append(f"a tau of {times:.0f} times the length of the catalog")
    if signs:
        warn(
            PoorFitWarning,
            f"the fit has {' and '.join(signs)}. Most often the region is much larger "
            "than where the background events are, or the completeness magnitude is "
            "too low. Do not trust forecasts from it",
        )


class EtasCatalog(NamedTuple):
    """What `simulate_etas()` makes."""

    #: The events.
    catalog: T.EventTables
    #: A row for each event: the one that triggered it.
    parents: pd.DataFrame


@cite("ogata1998", "zhuang2002", "mizrahi2021")
@compiled_names(start="time_min", end="time_max", max_magnitude="magnitude_max")
def simulate_etas(
    parameters,
    region,
    time_min,
    time_max,
    *,
    catalog=None,
    magnitude_max: float = np.inf,
    seed: int = 0,
) -> EtasCatalog:
    """
    A random catalog of the ETAS model, on its own or as the continuation of
    another: a forecast.

    Parameters
    ----------
    parameters : pandas.DataFrame or Mapping
        The parameters that `fit_etas()` returns, or a mapping of their
        names to values, without the ``branching_ratio``. ``tau`` may be
        infinite if ``p`` is above 1.
    region : sequence of (float, float)
        The corners (latitude, longitude; degrees) of the polygon of the
        catalog, as in `fit_etas()`. The background rate is that of the
        whole region, wherever its corners are.
    time_min, time_max : datetime-like
        The first and the last time of the catalog. A forecast can start at
        the very time of an earthquake of ``catalog``.
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame, optional
        The events up to ``time_min``, itself included, whose aftershocks go on
        in the new catalog. Those after ``time_min`` and those below the reference
        magnitude are not read. Without it nothing happened before.
    magnitude_max : float, default inf
        The largest magnitude that the region can have.
    seed : int, default 0
        The seed of the random numbers. Another one gives another catalog: for a
        forecast, make a thousand and count.

    Returns
    -------
    catalog : EventTables
        The events in the region, in the order of time, without depths.
    parents : pandas.DataFrame
        One row per event: its ``event_id``, whether it is a background
        event (``is_background``), and the event that triggered it
        (``parent_event_id``), one of ``catalog`` or of these; missing for
        a background event, and for one triggered by a new event outside the
        region.

    Examples
    --------
    ```python
    from seis import catalog

    region = [(34, -119), (34, -115), (37, -115), (37, -119)]
    model = {
        "background_rate": 0.2, "k": 0.2, "alpha": 1.5, "c": 600, "p": 1.1,
        "tau": 1e8, "d": 1e6, "gamma": 1.2, "q": 1.7, "b_value": 1.0,
        "reference_magnitude": 2.95,
    }  # fmt: skip
    made = catalog.simulate_etas(model, region, "2020-01-01", "2021-01-01")
    print(len(made.parents), made.parents["is_background"].sum())
    ```

    More in the [guide](../user-guide/catalog.qmd#etas-forecasts).
    """
    if not isinstance(parameters, Mapping):
        names = parameters["parameter"]
        parameters = dict(zip(names, parameters["value"], strict=True))
    missing = [x for x in _catalog.ETAS_PARAMETERS if x not in parameters]
    if missing:
        raise ValueError(f"parameters: must have {', '.join(missing)}")
    model = {name: float(parameters[name]) for name in _catalog.ETAS_PARAMETERS}
    corners = _corners(region)
    ids, columns = pd.Index([]), [np.empty(0)] * 4
    if catalog is not None:
        ids, columns = _events(catalog)
    first, last = (float(epoch_seconds(time)) for time in (time_min, time_max))
    params = {"max_magnitude": magnitude_max, "seed": seed}
    found = _catalog.simulate_etas(*columns, model, corners, first, last, **params)

    names = ("time", "latitude", "longitude", "magnitude")
    content = np.column_stack([found[name] for name in names])
    digests = (blake2b(row.tobytes(), digest_size=8).hexdigest() for row in content)
    new = [f"smi:local/seis/etas/event/{digest}" for digest in digests]
    inside = found["in_region"]
    events = pd.DataFrame(
        {
            "event_id": new,
            "time": from_seconds(found["time"]),
            "latitude": found["latitude"],
            "longitude": found["longitude"],
            "magnitude": found["magnitude"],
        }
    )
    # An event outside the region has no id that a user could look up.
    known = pd.Series([*ids, *new], dtype="str")
    known[len(ids) :] = known[len(ids) :].where(inside)
    parents = pd.DataFrame(
        {
            "event_id": new,
            "is_background": found["parent"] < 0,
            "parent_event_id": known.array.take(found["parent"], allow_fill=True),
        }
    )
    kept = parents[inside].reset_index(drop=True)
    tables = T.to_tables({"events": events[inside].reset_index(drop=True)})
    return EtasCatalog(tables, kept)
