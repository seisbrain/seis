"""Double-difference relocation with the HypoDD rewrite."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from seis._seis import hypodd as _hypodd
from seis.citations import cite
from seis.core import _warn
from seis.core import tables as T
from seis.core._params import Defaults, check_settings, takes_settings
from seis.core.stations import POSITION_TOLERANCE, StationsLike, channel_table
from seis.core.velocity import _checked_1d
from seis.locate._relocated import read_arrivals
from seis.locate.hypodd._catalog import (
    Inputs,
    catalog_picks,
    check_weights,
    checked_differential_times,
    collect,
    data_kinds,
    differential_time_columns,
    dt_frame,
    result_rows,
    schedule_array,
    schedule_frame,
)
from seis.warnings import AdjustedWarning, LocationFailedWarning, PoorFitWarning

#: The parameters of the bindings that are options of the functions.
_OPTIONS = (
    "max_station_distance",
    "min_obs",
    "solver",
    "start_from",
    "max_separation",
    "max_neighbors",
    "max_obs",
)
SETTINGS = Defaults(
    {
        k: v
        for k, v in (_hypodd.DEFAULTS | _hypodd.PH2DT_DEFAULTS).items()
        if k not in _OPTIONS
    }
)
"""
The ``settings`` of `relocate()` and `ph2dt_differential_times()` and their
defaults, under the names of HypoDD's and ph2dt's files, lengths in m. Give only
those that you change. Their docstrings say what each one does.
"""

#: The settings of `relocate()` and of `ph2dt_differential_times()`.
_HYPODD, _PH2DT = (
    SETTINGS.part(k for k in defaults if k not in _OPTIONS)
    for defaults in (_hypodd.DEFAULTS, _hypodd.PH2DT_DEFAULTS)
)

SCHEDULE = schedule_frame(_hypodd.SCHEDULE)
"""
The default ``schedule`` of `relocate()`, a DataFrame with a row for each set of
iterations; the [guide](../user-guide/hypodd.qmd#the-schedule) has its columns.
``hdd.SCHEDULE.assign(weight_ct_s=0.5)`` is one with another weight.
"""

#: What to do instead of giving HypoDD a 3D velocity model.
THREE_D_ALTERNATIVE = (
    "relocate with seis.locate.growclust.relocate and travel-time grids of the 3D "
    "model (grids=)"
)


@takes_settings(_PH2DT)
def ph2dt_differential_times(
    catalog,
    stations: StationsLike,
    *,
    max_separation: float = 10000.0,
    max_neighbors: int = 10,
    min_obs: int = 8,
    max_obs: int = 50,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    r"""
    Differential times of a catalog's picks, for the pairs that ph2dt chooses.

    ph2dt, a program of HypoDD, links each event to a few of its nearest
    neighbors, which HypoDD's equations need: they grow with the pairs. For
    GrowClust and for correlations take every pair, with
    `seis.locate.catalog_differential_times()`.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Located events: anything `seis.core.to_tables()` reads.
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m).
    max_separation : float, default 10000
        Largest distance (m) between the hypocenters of a pair.
    max_neighbors : int, default 10
        Neighbors that the search of each event takes, nearest first.
    min_obs : int, default 8
        Fewest times of a pair. `relocate()` has a ``min_obs`` of its own.
    max_obs : int, default 50
        Most times of a pair, from the nearest stations. Picks of a negative
        weight are used besides.
    settings : dict, optional
        ph2dt's other parameters by its own names, only those you change, such as
        ``{"maxdist": 200000.0}``:

        - ``minwght``, default 1e-05: Smallest weight of a pick; 0 takes those of
          weight 0 too. A negative weight counts with its size, and such a pick is
          always used.
        - ``maxdist``, default 500000: Farthest station (m) from a pair of events.
        - ``minlnk``, default 1: Times that make a pair count as one of the
          ``max_neighbors``, where that is more than ``min_obs``.

    Returns
    -------
    pandas.DataFrame
        The [differential times](../user-guide/io.qmd#differential-times), with
        ``travel_time_1`` and ``travel_time_2`` (s).

    Notes
    -----
    A time is left out as an outlier if it is larger than the events' distance
    allows: $\lvert \mathrm{dt} \rvert > s / v + 0.5\ \mathrm{s}$, with the
    distance $s$ (m) and $v$ 4000 m/s for P and 2300 m/s for S.

    Examples
    --------
    ```python
    import seis.locate.hypodd as hdd
    from seis import examples

    ex = examples.load()
    dt = hdd.ph2dt_differential_times(ex.catalog, ex.inventory, max_separation=8000.0)
    ```

    More in the [HypoDD guide](../user-guide/hypodd.qmd).
    """
    params = dict(
        max_separation=max_separation,
        max_neighbors=max_neighbors,
        min_obs=min_obs,
        max_obs=max_obs,
        **check_settings(settings, _PH2DT),
    )
    _hypodd.check_ph2dt_params(**params)
    tables = T.to_tables(catalog)
    _warn.if_none(tables.picks, "catalog: it has no picks")
    inputs = collect(tables, stations)
    cols, picks = catalog_picks(inputs)
    dt = _hypodd.ph2dt(inputs.events, inputs.stations, cols, **params)
    return dt_frame(dt, picks, cols["time"])


class Relocation(NamedTuple):
    """What `relocate()` finds."""

    #: The catalog, of the kind given, with the new origins.
    catalog: Any
    #: A row for each iteration of each cluster.
    iterations: pd.DataFrame


#: The columns of `Relocation.iterations` and their types.
_ITERATIONS = dict.fromkeys(
    [
        *("cluster", "iteration", "event_fraction", "ct_fraction", "cc_fraction"),
        *("rms_ct", "rms_cc", "x_shift", "y_shift", "depth_shift", "time_shift"),
        *("centroid_shift", "n_air_quakes", "condition_number"),
    ],
    np.float64,
) | dict.fromkeys(("cluster", "iteration", "n_air_quakes"), np.int64)


@cite("paige1982")
@takes_settings(_HYPODD)
def relocate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike,
    *,
    differential_times: pd.DataFrame,
    max_station_distance: float = 150000.0,
    min_obs: int = 8,
    schedule: pd.DataFrame | None = None,
    solver: str = "svd",
    start_from: str = "catalog",
    settings: Mapping | None = None,
) -> Relocation:
    r"""
    Relocate the events of a catalog relative to each other.

    HypoDD (Waldhauser & Ellsworth, 2000) moves the events of a cluster until
    the differences of their travel times fit the differential times, its double
    differences.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Located events: anything `seis.core.to_tables()` reads.
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m).
    velocity_model : pandas.DataFrame, str or PathLike
        A 1D model (`seis.core.velocity.layered_model()`), or the path of a
        file of one. Its first top is HypoDD's surface: write it above the events
        and at or below the lowest station.
    differential_times : pandas.DataFrame
        [Differential times](../user-guide/io.qmd#differential-times) of
        `ph2dt_differential_times()`,
        `seis.waveform.correlation_differential_times()` or both in one table.
        Those of a ``weight`` below 1e-5 are not used.
    max_station_distance : float, default 150000
        Farthest station (m) that is used, from the mean epicenter of all events
        of the catalog, whatever their cluster.
    min_obs : int, default 8
        Fewest times that must link two events. The function that made the table
        may have left out pairs with fewer.
    schedule : pandas.DataFrame, optional
        The iterations, a row for each set of them, with the columns of
        `SCHEDULE`, which is used by default.
    solver : str, default "svd"
        ``"svd"`` gives uncertainties and takes clusters of up to 200 events.
        ``"lsqr"`` takes any number, gives no uncertainties, and needs a
        ``damping`` in the ``schedule`` that suits the data; ``"svd"`` has none.
    start_from : str, default "catalog"
        Start from the locations of the ``"catalog"``, or from the ``"centroid"``
        of each cluster.
    settings : dict, optional
        HypoDD's other parameters by its own names, only those you change, such as
        ``{"maxgap": 200.0}``:

        - ``minds``, default 0: Smallest distance (m) of a station from a pair of
          events, measured from the middle of the two.
        - ``maxds``, default inf: Largest distance (m) of a station from a pair of
          events, measured alike.
        - ``maxgap``, default inf: Largest azimuthal gap (degrees) of the stations
          of a pair of events.
        - ``iaq``, default True: Leave out events that move above the surface ("air
          quakes"). False keeps them and resets their depth.

    Returns
    -------
    catalog : Catalog or EventTables
        The catalog, of the kind given. Each relocated event has a new
        preferred origin with the ``cluster``, its ``cluster_size``, the
        differential times used (``n_dt_p``, ``n_dt_s``) and, with
        ``solver="svd"``, 95 % uncertainties; its comment has the RMS residuals
        and the condition number. The others keep their origins, and a comment of
        the event says why. Without any differential times nothing is changed.
    iterations : pandas.DataFrame
        A row for each iteration of each ``cluster``, as in the table that HypoDD
        prints; none of a cluster whose solution failed. The columns:

        - ``iteration``: its number. One that finds air quakes is taken back and
          repeated without them, which counts as an iteration too. With
          ``iaq`` False it stands, and nothing is repeated.
        - ``event_fraction``, ``ct_fraction``, ``cc_fraction``: the parts of the
          cluster's events, of its times from picks and of those from
          cross-correlation that the limits of ``schedule`` have not removed, also
          where the times have no weight.
        - ``rms_ct``, ``rms_cc``: the RMS (s) of the weighted residuals of these
          times after the iteration.
        - ``x_shift`` (east), ``y_shift`` (north), ``depth_shift`` (m) and
          ``time_shift`` (s): how far the iteration moved the events, as means of
          the absolute values.
        - ``centroid_shift``: how far (m) the mean of the events is from where it
          started, in the one of the three directions where that is most.
        - ``n_air_quakes``: events found above the surface.
        - ``condition_number``: that of the equations, for ``solver="lsqr"`` an
          estimate.

        The residuals and shifts are missing in an iteration that was taken back,
        and the ``ct`` or ``cc`` columns without such times; the residuals also of
        times without weight.

    Notes
    -----
    The uncertainties are relative to the other events of the cluster, and
    usually much too small: they take every time to be independent and the
    velocity model to be right. That of a parameter $n$ is

    $$
    e_n = 1.96\,\sqrt{C_{nn}\,\mathrm{var}}, \qquad
    \mathrm{var} = \frac{1}{\max(M - 4N,\ 1)}
    \sum_{l=1}^{M} \left(r_l - \bar{r}\right)^2,
    $$

    with $C_{nn}$ of the solution's covariance, the weighted residuals $r_l$ of
    the $M$ times and their mean $\bar{r}$, for $N$ events
    ([About HypoDD](../about/hypodd.qmd#method)). There is none where the times
    cannot give one: they are no more than the unknowns, or fit exactly. The
    horizontal ellipse is along east and north, as HypoDD gives no covariance of
    the two.

    Examples
    --------
    ```python
    import seis.locate.hypodd as hdd
    import seis.locate.hypoinverse as hypo
    from seis import examples

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model).catalog
    dt = hdd.ph2dt_differential_times(located, ex.inventory)
    result = hdd.relocate(located, ex.inventory, ex.model, differential_times=dt)
    relocated = result.catalog
    ```

    More in the [HypoDD guide](../user-guide/hypodd.qmd).
    """
    model = _checked_1d(velocity_model, "HypoDD", THREE_D_ALTERNATIVE)
    params = dict(
        max_station_distance=max_station_distance,
        min_obs=min_obs,
        solver=solver,
        start_from=start_from,
        **check_settings(settings, _HYPODD),
    )
    # (made anew: a SCHEDULE that was changed in place is not the default)
    schedule = schedule_frame(_hypodd.SCHEDULE) if schedule is None else schedule
    params["schedule"] = schedule_array(schedule)
    times = checked_differential_times(differential_times)
    # HypoDD's surface is depth 0: its depths are from the top of the model.
    tops, vp, vs = (model[k].to_numpy(np.float64) for k in ("depth", "vp", "vs"))
    layers = (tops - tops[0], vp, vs)
    kinds = data_kinds(times)
    data = kinds[0] if len(kinds) == 1 else "both"
    _hypodd.check_params(data=data, model=layers, **params)
    # HypoDD reads no picks, but the new origins carry the arrivals.
    tables = T.given_tables(catalog, read_picks=read_arrivals(catalog))
    channels = channel_table(stations)
    if not len(times):
        if len(tables.events):
            what = (
                "differential times: the table has no rows, as of a single event or of "
                "limits (min_obs, max_separation, maxdist) that leave no pair: no "
                "event is relocated"
            )
            _warn.warn(LocationFailedWarning, what)
        none = pd.DataFrame(columns=list(_ITERATIONS)).astype(_ITERATIONS)
        return Relocation(T.output_results(catalog, tables, {}), none)
    inputs = collect(tables, channels, times)
    columns = differential_time_columns(times, inputs)
    check_weights(schedule, columns)
    out = _hypodd.relocate(
        inputs.events | {"depth": inputs.events["depth"] - tops[0]},
        inputs.stations | {"elevation": inputs.stations["elevation"] + tops[0]},
        *layers,
        catalog_dt=columns.get("ct"),
        cross_dt=columns.get("cc"),
        **params,
    )
    _warn_raised(inputs, out, tops[0])
    _warn_unlinked(out)
    out["events"]["depth"] += tops[0]
    results = result_rows(inputs, out, channels, max_station_distance)
    iterations = pd.DataFrame(out["iterations"])
    return Relocation(T.output_results(catalog, tables, results), iterations)


def _warn_raised(inputs: Inputs, result: dict, top: float) -> None:
    """An `AdjustedWarning` for the stations that HypoDD raised to its surface,
    the ``top`` of the velocity model."""
    used = np.unique(result["residuals"]["station"])
    raised = 0.0 - top - inputs.stations["elevation"][used]
    _warn.warn_events(
        AdjustedWarning,
        "below the first top of the velocity_model and raised to it, by up to "
        f"{raised.max(initial=0.0):.0f} m: write the first top at or below the lowest "
        "station (the first layer goes on up to the others)",
        [".".join(inputs.station_keys[i]) for i in used[raised > POSITION_TOLERANCE]],
        noun="station(s)",
    )


def _warn_unlinked(result: dict) -> None:
    """A `PoorFitWarning` for the clusters whose events the
    differential times of the last iteration that had a weight leave in
    separate groups."""
    events, last = result["events"], result["residuals"]
    n = len(events["status"])
    counts = last["weight"] != 0  # (a negative one is used with its size)
    used = {k: last[k][counts] for k in ("event_1", "event_2")}
    moved = np.flatnonzero(events["status"] == 0)
    links = coo_array(
        (np.ones(len(used["event_1"]), bool), (used["event_1"], used["event_2"])),
        shape=(n, n),
    )
    group = connected_components(links, directed=False)[1]
    sizes = pd.DataFrame({"cluster": events["cluster"][moved], "group": group[moved]})
    sizes = sizes.value_counts().reset_index(name="events")
    sizes = sizes[sizes["cluster"].duplicated(keep=False)]
    _warn.warn_events(
        PoorFitWarning,
        "with groups of events that no differential time links, relocated as one: "
        "the positions of the groups relative to each other mean nothing. A larger "
        "min_obs can keep them apart",
        [
            f"{cluster} (groups of {', '.join(map(str, of['events'].iloc[:5]))}"
            f"{', ...' if len(of) > 5 else ''} events)"
            for cluster, of in sizes.groupby("cluster")
        ],
        noun="cluster(s)",
    )
