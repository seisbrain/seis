"""Relative relocation of earthquake clusters with the GrowClust rewrite."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping

import numpy as np
import pandas as pd

from seis._seis import growclust as _growclust
from seis.core import _warn
from seis.core import grid as G
from seis.core import tables as T
from seis.core._params import Defaults, check_settings, takes_settings
from seis.core.select import PHASE_CODES
from seis.core.stations import StationsLike, channel_table, receiver_elevation
from seis.core.velocity import (
    _checked_1d,
    check_layered_model,
    layer_nodes,
    model_from,
)
from seis.locate._relocated import carried_arrivals, read_arrivals
from seis.locate._spacing import WIDEST, spacing_around
from seis.locate.growclust._catalog import PROGRAM, inputs, result_rows
from seis.warnings import MissingStationWarning, SearchEdgeWarning

#: The parameters of the binding that are options of `relocate()`.
_OPTIONS = (
    "min_good_cc",
    "max_rms",
    "min_obs",
    "n_bootstrap",
    "seed",
)

#: The extent and steps of the travel-time tables, None for the default.
_TABLE = ("tt_dep1", "tt_del1", "tt_ddep", "tt_ddel")

#: The most steps of a travel-time table for a small network, along depth and
#: along distance, where an event is deep or far away.
_MOST_STEPS = 1000

SETTINGS = Defaults({k: v for k, v in _growclust.DEFAULTS.items() if k not in _OPTIONS})
"""
The ``settings`` of `relocate()` and their defaults, under GrowClust's own
names, lengths in m and times in s. Give only those that you change. Its
docstring says what each one does.
"""

#: The settings of the travel-time tables, which a run with grids has not.
_TABLE_SETTINGS = (
    *(k for k in SETTINGS if k.startswith("tt_")),
    "rayparam_min",
    "vpvs_factor",
)
#: The settings of GrowClust3D, for a run with grids alone.
_GRID_SETTINGS = ("maxlink", "nbeststa", "torgdifmax", "shallowmode")

#: What to do with a 3D velocity model, which the relocation does not take.
THREE_D_ALTERNATIVE = (
    "compute its travel-time grids first, grids = "
    "seis.locate.nonlinloc.travel_time_grids(stations, velocity_model) (labels= "
    "limits them to the stations the differential times use), then relocate with "
    "grids=grids and no velocity_model"
)


@takes_settings(SETTINGS)
def relocate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike | None = None,
    *,
    differential_times: pd.DataFrame,
    fill_cc: float | None = None,
    grids=None,
    min_good_cc: float = 0.6,
    max_rms: float = 0.2,
    min_obs: int = 0,
    n_bootstrap: int = 0,
    seed: int = 0,
    settings: Mapping | None = None,
):
    """
    Relocate the events of a catalog relative to each other.

    GrowClust (Trugman & Shearer, 2017) joins events into clusters, best
    correlated first, and moves them to fit their differential times. With
    travel-time ``grids`` it is GrowClust3D (Trugman et al., 2023).

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Located events: anything `seis.core.to_tables()` reads.
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m).
    velocity_model : pandas.DataFrame, str or PathLike, optional
        A 1D model (`seis.core.velocity.layered_model()`), or the path of a
        file of one. Give this or ``grids``.
    differential_times : pandas.DataFrame
        [Differential times](../user-guide/io.qmd#differential-times) of
        `seis.locate.catalog_differential_times()`,
        `seis.waveform.correlation_differential_times()` or both in one table.
        Times with a negative correlation are not used.
    fill_cc : float, optional
        The correlation of the times that have none (``cc``): 1.0 for catalog
        times alone, 0.0 to rank them below measured ones. Without it, such
        times are an error.
    grids : seis.Spool or sequence of seis.Patch, optional
        Travel-time grids of each station, for P and for S where it has such
        times, as `seis.locate.nonlinloc.travel_time_grids()` gives them for
        a 3D model.
    min_good_cc : float, default 0.6
        Smallest correlation of a good time. The good ones alone count for
        ``min_obs`` and the residuals and, without ``grids``, choose which
        events are joined first. The others still move the events.
    max_rms : float, default 0.2
        Largest RMS residual (s) with which two clusters are joined.
    min_obs : int, default 0
        Fewest good times that must link two events.
    n_bootstrap : int, default 0
        Number of bootstrap resamples, for uncertainties: 0 or at least 3.
    seed : int, default 0
        Seed of the bootstrap's random numbers.
    settings : dict, optional
        GrowClust's other parameters by its own names, only those you change, such
        as ``{"hshiftmax": 5000.0}``:

        - ``rpsavgmin``, default 0: Smallest mean correlation of a pair of events,
          over all its times.
        - ``delmax``, default 80000: Farthest station (m), from the middle of a
          pair, of a good time. It leaves no station out: select the rows of
          ``differential_times`` for that.
        - ``distmax``, default 8000: Largest distance (m) of two clusters' centroids
          in the catalog to try a merge.
        - ``distmax2``, default 6000: The same distance as relocated: a merge that
          leaves the centroids farther apart is not made.
        - ``hshiftmax``, default 2000: Largest horizontal shift (m) of a cluster in
          a merge.
        - ``vshiftmax``, default 2000: Largest vertical shift (m) of a cluster in a
          merge.
        - ``nclustshiftmin``, default 1: Smallest cluster that the two limits of the
          shift apply to.
        - ``rmedmax``, default 0.1: Largest median absolute residual (s) of a merge.
        - ``boxwid``, default 3000: First width (m) of the box of the grid search.
        - ``nit``, default 15: Iterations of the grid search, each in a smaller box.
        - ``irelonorm``, default 1: Misfit of the grid search: 1 for the mean
          absolute residual (L1), 2 for the mean square (L2), 3 for the robust mean,
          which gives outliers little weight.
        - ``samp_type``, default 2: What the bootstrap draws from: 1 for the times
          of each pair, 2 for all times.
        - ``tt_dep0``, default 0: First depth (m below the datum) of the travel-time
          table. Like the other ``tt_`` settings, ``rayparam_min`` and
          ``vpvs_factor``, for a ``velocity_model``.
        - ``tt_dep1``, default None: Last depth (m below the datum) of the table;
          None: as deep as the events need.
        - ``tt_ddep``, default None: Spacing (m) of the depths of the table, and of
          the points at which the model is sampled; None: 500, or a fiftieth of the
          width of a network under 25 km, at least 20.
        - ``tt_del0``, default 0: First distance (m) of the table.
        - ``tt_del1``, default None: Last distance (m) of the table; None: as far as
          the stations need.
        - ``tt_ddel``, default None: Spacing (m) of the distances of the table;
          None: 1000, or a 25th of the width of a network under 25 km, at least 40.
        - ``rayparam_min``, default 0: Smallest ray parameter (s/m) of a downgoing P
          ray, to leave out head waves of deep layers; below 0 GrowClust's own two
          for P and S.
        - ``vpvs_factor``, default 1.732: ``rayparam_min`` for S is this times that
          for P. Not the Vp/Vs of your model, and without effect while
          ``rayparam_min`` is 0.
        - ``maxlink``, default 12: With ``grids``: most pairs of events that
          relocate two clusters (10 with a ``velocity_model``).
        - ``nbeststa``, default 24: With ``grids``: a pair is ranked by the mean of
          its so many best correlations, those below ``min_good_cc`` too; with
          fewer, zeros fill up.
        - ``torgdifmax``, default 10: With ``grids``: largest origin-time shift (s)
          of a merge.
        - ``shallowmode``, default "flat": With ``grids``: travel times above the
          top of a grid, ``"flat"`` (those at the top), ``"reflect"``, ``"linear"``
          or ``"throw"`` (an error).

    Returns
    -------
    Catalog or EventTables
        The catalog, of the kind given. Each relocated event has a new
        preferred origin with the ``cluster``, its ``cluster_size``, the
        differential times used (``n_dt_p``, ``n_dt_s``), the RMS residual
        and, from a bootstrap, uncertainties. The others keep their origins
        and have a comment that says why.

    Examples
    --------
    ```python
    import seis.locate.growclust as grow
    import seis.locate.hypoinverse as hypo
    from seis import examples, locate

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    dt = locate.catalog_differential_times(located)
    relocated = grow.relocate(
        located, ex.inventory, ex.model, differential_times=dt, fill_cc=1.0
    )
    ```

    More in the [GrowClust guide](../user-guide/growclust.qmd).
    """
    if (velocity_model is None) == (grids is None):
        raise ValueError("give either a velocity_model or grids")
    if grids is None:
        model = _checked_1d(velocity_model, "GrowClust", THREE_D_ALTERNATIVE)
        settings = check_settings(
            settings, SETTINGS, _GRID_SETTINGS, "a velocity_model"
        )
    else:
        settings = check_settings(settings, SETTINGS, _TABLE_SETTINGS, "grids")
    params = dict(
        min_good_cc=min_good_cc,
        max_rms=max_rms,
        min_obs=min_obs,
        n_bootstrap=n_bootstrap,
        seed=seed,
        **settings,
    )
    # (The travel-time tables' own settings are checked with their extent,
    # which the events decide.)
    _growclust.check_params(
        three_d=grids is not None,
        **{k: v for k, v in params.items() if not k.startswith("tt_")},
    )
    # GrowClust reads no picks, but the new origins carry the arrivals.
    tables = T.given_tables(catalog, read_picks=read_arrivals(catalog))
    channels = channel_table(stations)
    events, sites, arrays = inputs(tables, channels, differential_times, fill_cc)
    if grids is None:
        # (a station is at its first channel, as in `inputs()`)
        places = channels.drop_duplicates(["network", "station"])
        spacing = spacing_around(places["latitude"], places["longitude"])
        out, top = _relocate_1d(arrays, sites, model, params, spacing)
    else:
        out, top = _relocate_3d(arrays, sites, grids, params)
    if out["warnings"]:
        _warn.warn(SearchEdgeWarning, "GrowClust: " + "; ".join(out["warnings"]))
    limits = {**SETTINGS, **params}
    results = result_rows(events, arrays, out["events"], len(tables.events), limits)
    origins = results["origins"]
    above = origins[origins["depth"] < top]
    _warn.warn_events(
        SearchEdgeWarning,
        f"relocated above the top of the model ({top:g} m below sea level): check "
        "the model and the depths",
        [
            f"{e} ({d:.0f} m)"
            for e, d in zip(above["event_id"], above["depth"], strict=True)
        ],
    )
    results["arrivals"] = carried_arrivals(tables, origins, channels, PROGRAM)
    return T.output_results(catalog, tables, results)


def _relocate_1d(
    arrays: dict,
    sites: pd.DataFrame,
    model: pd.DataFrame,
    params: dict,
    spacing: float,
):
    """The binding's results with travel-time tables of a 1D model, and the
    top of the tables (m below sea level). ``spacing`` (m) is that of the depths
    for the network's width."""
    # GrowClust takes differences and means of longitudes as they are. Where an event
    # and its station are on two sides of the date line, those below 0 go on past 180.
    lon, site = arrays["longitude"], arrays["station_longitude"]
    apart = [lon[arrays[k]] - site[arrays["station"]] for k in ("event_1", "event_2")]
    turn = 360.0 * (np.abs(apart).max(initial=0.0) > 180.0)
    arrays["longitude"] = lon + turn * (lon < 0.0)
    arrays["station_longitude"] = site + turn * (site < 0.0)
    # GrowClust puts its stations and the top of its model at one datum: the
    # mean elevation of the stations used, as its station format 2 does.
    used = np.unique(arrays["station"])
    datum = float(receiver_elevation(sites)[used].mean()) if len(used) else 0.0
    deepest = float(arrays["depth"].max()) if len(arrays["depth"]) else 10000.0
    # As far as the events and stations need, in whole km.
    ends = {
        "tt_dep1": 1000.0 * math.ceil(deepest / 1000.0 * 1.5 + 10.0),
        "tt_del1": 1000.0 * math.ceil(_farthest_station(arrays) / 1000.0 + 20.0),
    }
    params = ends | {
        k: v for k, v in params.items() if k not in _TABLE or v is not None
    }
    share = spacing / WIDEST
    for step, first, last, usual in (
        ("tt_ddep", "tt_dep0", "tt_dep1", 500.0),
        ("tt_ddel", "tt_del0", "tt_del1", 1000.0),
    ):
        span = params[last] - params.get(first, SETTINGS[first])
        params.setdefault(step, _table_step(usual * share, usual, span))
    depth, vp, vs = model_nodes(model, deepest, datum)
    out = _growclust.relocate(
        **arrays,
        model_depth=depth,
        model_vp=vp,
        model_vs=vs,
        datum=datum,
        **params,
    )
    return out, 0.0 - datum


def _table_step(step: float, usual: float, span: float) -> float:
    """The step (m) of a travel-time table ``span`` m long: ``step``, or more where
    that would be over `_MOST_STEPS`, so that the last node is at the end; or the
    ``usual`` one, if that is no larger."""
    step = max(step, span / _MOST_STEPS)
    if not step < usual:
        return usual
    return span / max(math.ceil(span / step - 1e-9), 1) if span > 0 else step


def _relocate_3d(arrays: dict, sites: pd.DataFrame, grids, params: dict):
    """The binding's results with travel-time grids, and the highest top of
    the grids (m below sea level)."""
    grids = [grid for grid, _ in G.time_grids(grids)]
    projections = {G.projection_of(g) for g in grids}
    if len(projections) != 1 or None in projections:
        raise ValueError("grids: give at least one, all with the same projection")
    used, index = _station_grids(grids, sites)
    without = (index < 0).all(axis=0)[arrays["station"]]
    if len(without) and without.all():
        label = G.station_label(*sites.loc[0, ["network", "station", "location"]])
        raise ValueError(
            "grids: none is for a station of the differential times: the first is for "
            f"{grids[0].attrs['station']}, the first station {label}"
        )
    names = (sites["network"] + "." + sites["station"]).to_numpy(dtype=object)
    _warn.warn_events(
        MissingStationWarning,
        "without travel-time grids, their differential times left out",
        names[arrays["station"][without]],
        noun="station(s)",
    )
    for name in ("event_1", "event_2", "station", "phase", "dt", "cc"):
        arrays[name] = arrays[name][~without]
    lacks = index[arrays["phase"], arrays["station"]] < 0
    if lacks.any():
        k = int(np.argmax(lacks))
        phase = "PS"[arrays["phase"][k]]
        raise ValueError(
            f"grids: station {names[arrays['station'][k]]} has {phase} differential "
            f"times and no {phase} grid"
        )
    specs = []
    for grid in used:
        values, origin, spacing = G._nll_arrays(grid)
        kind = "distance" if grid.ndim == 2 else "volume"
        specs.append((values, kind, tuple(origin), tuple(spacing)))
    out = _growclust.relocate_3d(
        **arrays,
        projection=projections.pop(),
        grids=specs,
        p_grid=index[PHASE_CODES["P"]],
        s_grid=index[PHASE_CODES["S"]],
        **params,
    )
    return out, min(g.get_coord("depth").min() for g in grids)


def _station_grids(grids: list, sites: pd.DataFrame):
    """
    The travel-time grids of the stations ``sites``, and the position among
    them of each station's (columns) P and S grid (rows), -1 for none. A
    station takes the grids of its network and station: of the one location
    there is, or else of its first channel's.
    """
    by_station: dict[tuple[str, str], dict[str, dict]] = {}
    for grid in grids:
        label, phase = grid.attrs["station"], grid.attrs.get("phase")
        if phase not in PHASE_CODES:
            raise ValueError(
                f"grids need the phase 'P' or 'S', not {phase!r} (station {label}): "
                "leave others out, grids.select(phase=['P', 'S'])"
            )
        network, station, location = G._label_codes(label)
        locations = by_station.setdefault((network, station), {})
        phases = locations.setdefault(location, {})
        if phase in phases:
            raise ValueError(f"grids has two {phase} grids of station {label}")
        phases[phase] = grid
    used = []
    index = np.full((len(PHASE_CODES), len(sites)), -1, dtype=np.int64)
    codes = zip(sites["network"], sites["station"], sites["location"], strict=True)
    for k, (network, station, location) in enumerate(codes):
        locations = by_station.get((network, station), {})
        if len(locations) == 1:
            (location,) = locations
        for phase, grid in locations.get(location, {}).items():
            index[PHASE_CODES[phase], k] = len(used)
            used.append(grid)
    return used, index


def model_nodes(
    velocity_model: pd.DataFrame, max_source_depth: float, datum: float = 0.0
):
    """
    Depth, Vp and Vs points of a layered model as GrowClust reads them.

    Interfaces are repeated depths, and the points extend below
    ``max_source_depth`` (m below sea level) as the reference wrapper does.
    The model's depths are m below sea level and its velocities m/s, as
    everywhere in seis. GrowClust measures its model's depths from the
    datum, the top of its model, where its stations are: ``datum`` (m
    above sea level, e.g. the mean station elevation). The returned
    depths are therefore m below the datum (model depth + ``datum``),
    starting at 0. A model whose top is below the datum has its top layer
    extended up to it; the part of a model above the datum is cut off.
    """
    given = check_layered_model(velocity_model)
    deepest = float(given["depth"].iloc[-1])
    bottom = max(max_source_depth * 2 + 20000.0, deepest + 10000.0)
    top = -float(datum)
    model = model_from(given, top)
    # (new arrays: the layers as piecewise-linear profiles)
    depth, vp = layer_nodes(model, bottom, "P")
    _, vs = layer_nodes(model, bottom, "S")
    return depth - top, vp, vs


#: Largest radius of curvature of the WGS84 ellipsoid (m, at the poles):
#: great circles on a sphere of this radius are at least as long as the
#: geodesics between the same geodetic coordinates.
_MAX_CURVATURE_RADIUS = 6378137.0 / math.sqrt(1.0 - 0.00669437999014)


def _farthest_station(arrays: dict) -> float:
    """An upper bound (m, within 0.5 %) of the epicentral distance between
    an event and a station that its differential times use: the largest
    chord between unit vectors, as a great circle on the sphere of
    `_MAX_CURVATURE_RADIUS`."""

    def unit(lat, lon):
        lat, lon = np.radians(lat), np.radians(lon)
        return np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)

    st = arrays["station"]
    s = unit(arrays["station_latitude"], arrays["station_longitude"])
    e = unit(arrays["latitude"], arrays["longitude"])
    chord2 = 0.0
    for ev in (arrays["event_1"], arrays["event_2"]):
        d2 = sum((a[ev] - b[st]) ** 2 for a, b in zip(e, s, strict=True))
        chord2 = float(d2.max(initial=chord2))
    return 2 * _MAX_CURVATURE_RADIUS * math.asin(min(math.sqrt(chord2) / 2, 1.0))
