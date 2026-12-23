"""
The ETAS model of background events and their aftershocks (the Rust crate
``seis-catalog``): fitted to a catalog, and random catalogs of it.
"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import blake2b

import numpy as np
import pandas as pd

from seis._seis import catalog as _catalog
from seis.catalog._decluster import _events
from seis.catalog._magnitudes import DEFAULTS
from seis.citations import cite
from seis.core import tables as T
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


@cite("ogata1998", "zhuang2002", "mizrahi2021")
def fit_etas(
    catalog,
    completeness_magnitude: float,
    region,
    *,
    start=None,
    end=None,
    magnitude_bin: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r"""
    Fit the ETAS model to a catalog: background events, and the aftershocks
    that every event can have, aftershocks too (Ogata, 1998).

    Instead of putting each event in one cluster, it gives the probability
    that it is a background event, and the numbers of aftershocks to expect.

    Parameters
    ----------
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog or Event
        Anything `seis.core.to_tables()` reads. An event counts with its
        preferred origin and magnitude, else its last.
    completeness_magnitude : float
        The magnitude from which the catalog has every event, such as
        `seis.catalog.completeness_magnitude()` gives. Smaller events are
        left out.
    region : sequence of (float, float)
        The corners (latitude, longitude; degrees) of the polygon in which
        the model explains the events. Its sides are straight in latitude
        and longitude. The longitudes of one across the antimeridian go on
        beyond 180. Events outside it count as triggers only, so give the
        catalog a margin around it.
    start, end : datetime-like, optional
        The first and the last time of the events to explain, by default
        those of all events of the catalog, also of the small ones and those
        without a magnitude: a time without larger events counts. Earlier
        events count as triggers only: with a ``start`` some years after that
        of the catalog, the first events are not taken for background events
        for want of their triggers.
    magnitude_bin : float, optional
        The width of the bins to which the magnitudes are rounded (default
        0.1); 0 for magnitudes that are not.

    Returns
    -------
    parameters : pandas.DataFrame
        One row per parameter: its name (``parameter``), ``value``, one
        standard deviation (``uncertainty``), the 95 % interval (``lower``
        to ``upper``) and the ``resolution``: the part of the value that
        comes from the catalog, 1, and not from what is assumed before the
        fit, 0. The parameters are

        - ``background_rate``: background events per day in the region.
        - ``k`` and ``alpha``: an event of magnitude $M$ has
          $k \, e^{\alpha (M - M_0)}$ direct aftershocks on average.
        - ``c`` (s), ``p`` and ``tau`` (s): their rate falls with the time
          $t$ after it as $(t + c)^{-p} \, e^{-t / \tau}$.
        - ``d`` (m²), ``gamma`` and ``q``: their density falls with the
          distance $r$ from it as $(r^2 + d \, e^{\gamma (M - M_0)})^{-q}$.
        - ``b_value``: of the events explained.
        - ``reference_magnitude``: $M_0$, half a ``magnitude_bin`` below
          the completeness magnitude. It is not fitted.
        - ``branching_ratio``: the mean number of direct aftershocks of an
          event of any magnitude, infinite if ``alpha`` is not below
          $b \ln 10$. At 1 and above, sequences need not end.

        ``attrs`` has the ``area`` (m²) of the region, whether the fit
        ``converged``, and the ``confidence_level`` (95) of the intervals.
    events : pandas.DataFrame
        One row per event used, in the order of the catalog:

        - ``event_id``.
        - ``background_probability``: that it is a background event; NaN for
          the events that count as triggers only.
        - ``parent_event_id`` and ``parent_probability``: the event that
          most probably triggered it, and how probably; missing without an
          earlier event near enough.
        - ``n_aftershocks``: the number of its direct aftershocks in the
          catalog, the sum of the probabilities that it triggered each.
        - ``expected_aftershocks``: the number that the model gives an event
          of its magnitude, place and time, in the region until ``end``.

    Raises
    ------
    ValueError
        If the region has no clear inside, no event is in it (the longitudes
        may come first), or fewer than two different magnitudes are.

    Warns
    -----
    EventSkippedWarning
        For events without a magnitude, an origin time or an epicentre,
        which are left out.
    PoorFitWarning
        If the fit stopped before its best parameters; or if its
        ``branching_ratio`` is 1 or more, or its ``tau`` more than 10 times the
        time from ``start`` to ``end``. Then the background events are most
        often in a small part of the ``region``, or events are missing above the
        ``completeness_magnitude``. Do not trust forecasts from such a fit.

    Notes
    -----
    The parameters are those of the highest posterior probability: the
    likelihood of the events, times wide distributions of what is usual for
    each parameter, which decide only where the catalog says nothing. The
    uncertainties are those of the normal distribution with the same
    curvature there. They are of the finite number of events, not of the
    choice of the region, the times and the completeness magnitude: compare
    a few.

    The background is the same everywhere in the region. Where background
    events are on a few faults instead, the model takes their closeness for
    triggering, and the uncertainties do not show it: with all of them in
    half of the region, a branching ratio of 0.57 came out as 0.86, and with
    them in a fifth as 2.3. A region drawn around the seismicity gave 0.59.
    The `PoorFitWarning` finds most of these, but not all: in simulations, 82 %
    of the wrong fits with the background in half of the region, and nearly all
    with it in a fifth.

    With an ``alpha`` near $b \ln 10$ the ``branching_ratio`` is that of rare,
    very large events, and can be above 1 for no other reason. A simulation then
    needs a ``max_magnitude``.

    A catalog that lacks small events in the hours after large ones, as
    most do, gives an ``alpha`` too small and a ``k`` too large. A higher
    completeness magnitude lessens this, but the aftershocks of the events
    below it then count as background events, and ``p`` is a bit too small.

    Pairs of events farther apart than 100 rupture lengths of the earlier
    one, and 50 km, are taken as unrelated.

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
    events, _ = catalog.simulate_etas(model, region, "2010-01-01", "2020-01-01")
    parameters, events = catalog.fit_etas(events, 3.0, region)
    print(parameters.round(3))
    ```
    """
    params = DEFAULTS["fit_etas"].collect(locals())
    corners = _corners(region)
    tables = T.to_tables(catalog, read_picks=False)
    times = reference_origins(tables)["time"]
    params["start"] = float(epoch_seconds(times.min() if start is None else start))
    params["end"] = float(epoch_seconds(times.max() if end is None else end))
    ids, columns = _events(tables)
    found = _catalog.fit_etas(*columns, completeness_magnitude, corners, **params)
    if not found["converged"]:
        what = "a region that the seismicity fills, or more events"
        search_stopped("parameters", what)
    names = ("parameter", "value", "uncertainty", "lower", "upper", "resolution")
    parameters = pd.DataFrame(found["parameters"], columns=names)
    value = dict(zip(parameters["parameter"], parameters["value"], strict=True))
    _judge(value, params["end"] - params["start"])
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
    return parameters, events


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


@cite("ogata1998", "zhuang2002", "mizrahi2021")
def simulate_etas(
    parameters,
    region,
    start,
    end,
    *,
    catalog=None,
    max_magnitude: float | None = None,
    seed: int | None = None,
) -> tuple[T.EventTables, pd.DataFrame]:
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
    start, end : datetime-like
        The first and the last time of the catalog. A forecast can start at
        the very time of an earthquake of ``catalog``.
    catalog : EventTables, Mapping, or an ObsPy or pydantic Catalog or Event, optional
        The events up to ``start``, itself included, whose aftershocks go on
        in the new catalog. Those after ``start`` and those below the reference
        magnitude are not read. Without it nothing happened before.
    max_magnitude : float, optional
        The largest magnitude that the region can have (default: any).
    seed : int, optional
        The seed of the random numbers (default 0). Another one gives another
        catalog: for a forecast, make a thousand and count.

    Returns
    -------
    events : EventTables
        The events in the region, in the order of time, without depths.
    parents : pandas.DataFrame
        One row per event: its ``event_id``, whether it is a background
        event (``is_background``), and the event that triggered it
        (``parent_event_id``), one of ``catalog`` or of these; missing for
        a background event and for one triggered from outside the region.

    Raises
    ------
    ValueError
        If the region has no clear inside, a parameter is missing or cannot
        be, or the model gives more than 5 million events, as one with a
        branching ratio above 1 can.

    Warns
    -----
    EventSkippedWarning
        For events of ``catalog`` without a magnitude, an origin time or an
        epicentre, which are left out.

    Notes
    -----
    Aftershocks spread beyond the region and can trigger others in it, but no
    background events come from outside: near the edges a catalog has a few
    aftershocks too few. For exact numbers there, simulate a larger region,
    with a background rate for its larger area.

    Examples
    --------
    The numbers of events in the week after an earthquake of magnitude 6:

    ```python
    import pandas as pd

    from seis import catalog

    region = [(34, -119), (34, -115), (37, -115), (37, -119)]
    model = {
        "background_rate": 0.2, "k": 0.2, "alpha": 1.5, "c": 600, "p": 1.1,
        "tau": 1e8, "d": 1e6, "gamma": 1.2, "q": 1.7, "b_value": 1.0,
        "reference_magnitude": 2.95,
    }  # fmt: skip
    main = pd.DataFrame(
        {
            "event_id": ["main"], "time": pd.to_datetime(["2020-01-01"]),
            "latitude": 35.5, "longitude": -117.0, "magnitude": 6.0,
        }
    )  # fmt: skip
    week = ("2020-01-01", "2020-01-08")
    numbers = []
    for seed in range(100):
        future, _ = catalog.simulate_etas(
            model, region, *week, catalog={"events": main}, seed=seed
        )
        numbers.append(len(future.events))
    print(pd.Series(numbers).quantile([0.05, 0.5, 0.95]))
    ```
    """
    params = DEFAULTS["simulate_etas"].collect(locals())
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
    first, last = (float(epoch_seconds(time)) for time in (start, end))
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
    return T.to_tables({"events": events[inside].reset_index(drop=True)}), kept
