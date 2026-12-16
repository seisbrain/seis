"""
Catalogs for `seis.locate.growclust`, on the shared event tables
(`seis.core.tables`): ObsPy and obsplus pydantic catalogs and event
tables are read with `seis.core.tables.to_tables()`, relocated with
`seis.locate.growclust.relocate_tables()`, and the results returned as new
preferred origins with `seis.core.tables.output_results()`.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import xarray as xr

from seis.core import tables as T
from seis.core._params import reject_unknown
from seis.core._uncertainty import MAD_LEVEL
from seis.core.select import reference_origins
from seis.core.stations import StationsLike, channel_table
from seis.locate._relocated import carried_arrivals, read_arrivals
from seis.locate.growclust.core import (
    _GRID_KEYWORDS,
    _KEYWORDS,
    _PYTHON_KEYWORDS,
    _REPLACED,
    DEFAULTS,
    PROGRAM,
    _check_sizes,
    _checked,
    relocate_tables,
)


def _events(tables: T.EventTables) -> pd.DataFrame:
    """
    The events table of `relocate_tables()` from event tables: each
    event's id and reference origin (`seis.core.select.preferred_origins()`:
    the preferred origin, else the last), NaN or NaT where it has none.
    """
    ref = reference_origins(tables)
    return pd.DataFrame(
        {
            "event_id": ref["event_id"].to_numpy(dtype=object),
            "time": ref["time"].to_numpy("datetime64[ns]"),
            **{
                c: ref[c].to_numpy(np.float64)
                for c in ("latitude", "longitude", "depth")
            },
        }
    )


def events_table(catalog) -> pd.DataFrame:
    """
    Build the events table of `seis.locate.growclust.relocate_tables()` for a catalog.

    Parameters
    ----------
    catalog : Catalog, Event, EventTables or Mapping
        Anything `seis.core.tables.to_tables()` reads.

    Returns
    -------
    pandas.DataFrame
        One row per event, in catalog order: ``event_id`` (the tables'
        event ids: an event's resource id, ``x#2`` for the second event
        with id ``x``), ``time`` (``datetime64[ns]``), ``latitude``,
        ``longitude`` and ``depth`` (m below sea level) of each event's
        reference origin (the preferred one, else the last; NaN or NaT
        without one).
    """
    return _events(T.to_tables(catalog, read_picks=False))


def _n_events(catalog) -> int:
    """The number of events of a catalog input, without reading them."""
    if T.object_kind(catalog) != "tables":
        return len(T.events_of(catalog))
    if isinstance(catalog, T.EventTables):
        return len(catalog.events)
    events = catalog.get("events")
    return 0 if events is None else len(events)


def _comment(row) -> str:
    return (
        f"GrowClust cluster {row.cluster} with {row.cluster_size} events; "
        f"{row.n_pairs} pairs, {row.n_dt_p} P and {row.n_dt_s} S differential "
        f"times; rms P {row.rms_p:.3f} s, rms S {row.rms_s:.3f} s"
    )


def origin_rows(table: pd.DataFrame) -> pd.DataFrame:
    """
    Build new ``origins`` rows from a result table of `relocate_tables()`.

    Parameters
    ----------
    table : pandas.DataFrame
        A result table of `seis.locate.growclust.relocate_tables()`.

    Returns
    -------
    pandas.DataFrame
        One ``origins`` row (`seis.core.tables.new_rows()`) per
        relocated row: the location (depth in m below sea level),
        ``depth_type`` "from location", the RMS residual as
        ``standard_error``, the bootstrap MAD uncertainties (horizontal and
        depth in m, time in s; NaN without them), depth and time at the
        confidence level 50 (a MAD is the half-width of the central half of
        the bootstrap locations; a Gaussian's is 0.6745 sigma), horizontal
        without one (the quadrature sum of the east and north MADs, which
        is no percentile of the horizontal offsets), and a comment with the
        cluster number and size and the pair and differential-time counts
        and residuals. Each becomes its event's preferred origin.
    """
    rows = table[table["relocated"].to_numpy()]
    h = rows["horizontal_uncertainty"].to_numpy(np.float64)
    z = rows["depth_uncertainty"].to_numpy(np.float64)
    t = rows["time_uncertainty"].to_numpy(np.float64)

    def at_mad(x):
        # A median absolute deviation is the half-width of the central 50%.
        return np.where(np.isfinite(x), MAD_LEVEL, np.nan)

    return T.new_rows(
        "origins",
        PROGRAM,
        event_id=rows["event_id"].to_numpy(dtype=object),
        time=rows["time"].to_numpy("datetime64[ns]"),
        latitude=rows["latitude"].to_numpy(np.float64),
        longitude=rows["longitude"].to_numpy(np.float64),
        depth=rows["depth"].to_numpy(np.float64),
        depth_type="from location",
        standard_error=rows["standard_error"].to_numpy(np.float64),
        horizontal_uncertainty=h,
        preferred_description=np.where(
            np.isfinite(h), "horizontal uncertainty", ""
        ).astype(object),
        # (hypot of two MADs: no confidence level)
        depth_uncertainty=z,
        depth_confidence_level=at_mad(z),
        time_uncertainty=t,
        time_confidence_level=at_mad(t),
        comments=[_comment(r) for r in rows.itertuples(index=False)],
    )


def relocate(
    catalog,
    stations: StationsLike,
    velocity_model: xr.Dataset | str | os.PathLike | None = None,
    *,
    differential_times: pd.DataFrame,
    grids=None,
    projection=None,
    min_cc: float | None = None,
    max_station_distance: float | None = None,
    max_rms: float | None = None,
    min_pair_cc: float | None = None,
    min_cc_keep: float | None = None,
    min_good: int | None = None,
    p_only: bool | None = None,
    n_bootstrap: int | None = None,
    min_ray_parameter: float | None = None,
    tt_dep0: float | None = None,
    tt_dep1: float | None = None,
    tt_ddep: float | None = None,
    tt_del0: float | None = None,
    tt_del1: float | None = None,
    tt_ddel: float | None = None,
    distmax: float | None = None,
    distmax2: float | None = None,
    nclustshiftmin: int | None = None,
    hshiftmax: float | None = None,
    vshiftmax: float | None = None,
    rmedmax: float | None = None,
    boxwid: float | None = None,
    nit: int | None = None,
    norm: int | None = None,
    tdifmax: float | None = None,
    seed: int | None = None,
    samp_type: int | None = None,
    vpvs_factor: float | None = None,
    maxlink: int | None = None,
    nbeststa: int | None = None,
    torgdifmax: float | None = None,
    shallow: str | None = None,
    legacy_growclust: bool | None = None,
    inplace: bool = False,
    **extra,
):
    """
    Relocate a catalog with GrowClust or GrowClust3D.

    The algorithm is GrowClust (Trugman & Shearer, 2017) with a 1D velocity
    model, or GrowClust3D (Trugman et al., 2023) with a projection or
    travel-time grids. For a plain events table use
    `seis.locate.growclust.relocate_tables()`.

    Parameters
    ----------
    catalog : Catalog, Event, EventTables or Mapping
        An ObsPy or obsplus pydantic catalog or event, or event tables.
    stations : Inventory or pandas.DataFrame
        An ObsPy Inventory, or a station or channel table (elevations in m).
    velocity_model : xarray.Dataset, str or PathLike, optional
        1D model (`seis.core.velocity.layered_model()`, depths in m
        below sea level), or the path of a 1D model file, read with
        `seis.io.as_velocity_model()`; give this or ``grids``. A 3D
        model goes in as its travel-time grids (see Examples).
    differential_times : pandas.DataFrame
        The differential times of `seis.locate.growclust.relocate_tables()`
        (keyword only).
    grids : Mapping or iterable, optional
        Travel-time grids (`seis.core.grid`) keyed by ``(station
        label, phase)``, labels ``NET_STA_LOC``, as
        `seis.locate.nonlinloc.travel_time_grids()` returns them; selects
        GrowClust3D.
    projection : Projection or str, optional
        The GrowClust3D frame; selects GrowClust3D (with grids it defaults
        to theirs).
    min_cc : float, default 0.6
        Smallest correlation of a "good" observation (``rmin``).
    max_station_distance : float, default 80000.0
        Largest station distance (m) of a good observation (``delmax``).
    max_rms : float, default 0.2
        Largest RMS residual (s) of a cluster merge (``rmsmax``).
    min_pair_cc : float, default 0.0
        Smallest mean correlation of an event pair to keep the pair.
    min_cc_keep : float, default 0.0
        Smallest correlation of an observation to keep it at all (``rmincut``).
    min_good : int, default 0
        Smallest number of good observations to keep an event pair.
    p_only : bool, default False
        Keep only P differential times (``iponly``).
    n_bootstrap : int, default 0
        Number of bootstrap resamples for uncertainties (0: none; ``nboot``).
    min_ray_parameter : float, default 0.0
        Smallest P ray parameter (s/m) of a velocity model's tables.
    tt_dep0, tt_dep1, tt_ddep : float, optional
        Depths of the travel-time tables of a 1D velocity model (m below
        the datum): first, last and spacing, which is also the velocity
        model's interpolation step. None: `seis.locate.growclust.table_grid()`'s
        (0, 1.5 x the deepest event + 10000 m, at least 500 m).
    tt_del0, tt_del1, tt_ddel : float, optional
        Distances of the travel-time tables (m): first, last and spacing.
        None: `seis.locate.growclust.table_grid()`'s (0, the farthest station
        + 20000 m, at least 1000 m).
    distmax : float, default 8000.0
        Largest distance (m) between two cluster centroids to try a merge.
    distmax2 : float, default 6000.0
        Largest distance (m) between the relocated centroids of a merge.
    nclustshiftmin : int, default 1
        Smallest cluster size (events) to which the shift limits apply.
    hshiftmax : float, default 2000.0
        Largest horizontal shift (m) of a cluster centroid in a merge.
    vshiftmax : float, default 2000.0
        Largest vertical shift (m) of a cluster centroid in a merge.
    rmedmax : float, default 0.1
        Largest median absolute residual (s) of a merge.
    boxwid : float, default 3000.0
        Initial width (m) of the shrinking search box.
    nit : int, default 15
        Number of shrinking-box iterations.
    norm : int, default 1
        Misfit norm: 1 = L1, 2 = L2, 3 = robust L2 (``irelonorm``).
    tdifmax : float, default 30.0
        Largest absolute differential time (s); larger ones are left out.
    seed : int, default 0
        Seed of the bootstrap's random streams (``iseed``).
    samp_type : int, default 2
        Resampling: 1 = within each event pair, 2 = all differential times.
    vpvs_factor : float, default 1.732
        Vp/Vs of the S ray-parameter cut, or of a station's missing grid.
    maxlink : int, default 12
        GrowClust3D: largest number of event pairs linking two clusters.
    nbeststa : int, default 24
        GrowClust3D: number of best correlations averaged into a similarity.
    torgdifmax : float, default 10.0
        GrowClust3D: largest origin-time correction (s) of a merge.
    shallow : str, default "flat"
        GrowClust3D: travel times above the grid top (see Notes).
    legacy_growclust : bool, default False
        GrowClust3D: read grid projections as GrowClust3D does (see
        `seis.locate.growclust.relocate_tables()`).
    inplace : bool, default False
        Add the new origins to the events of ``catalog`` and return it.

    Returns
    -------
    Catalog or EventTables
        The catalog, of the kind of ``catalog``, in which every relocated event
        (part of a cluster of two or more) has a new preferred origin
        (depth in m below sea level) with the cluster number, size, data
        counts and residuals in a comment, the RMS residual as
        ``quality.standard_error``, with enough bootstrap resamples the MAD
        uncertainties (horizontal in ``origin_uncertainty``, depth and time
        errors; depth and time at confidence level 50), and the arrivals of
        the origin it started from: their picks, phases and weights, with
        the distances and azimuths from the new epicentre (no takeoff
        angles or residuals, which belong to the old hypocentre; trace new
        rays, e.g. with `seis.source.hash.focal_mechanisms()`'s
        ``velocity_models``).
        Other events keep their origins.

    Raises
    ------
    TypeError
        For a former keyword name (``rmin``, ``nboot``, ...), which the
        message replaces, and for a DataFrame as ``catalog``.
    ValueError
        As `seis.locate.growclust.relocate_tables()`, and for ``inplace`` with
        a mapping of tables.

    Warns
    -----
    GrowClustWarning
        As `seis.locate.growclust.relocate_tables()`.
    DuplicateWarning
        Objects that repeat a resource id within an event are used once.
    TimeOutOfRangeWarning
        Times outside ``datetime64[ns]`` of objects GrowClust does not use
        are dropped (the shared warning, not
        `seis.locate.growclust.TimeOutOfRangeWarning`, which is for
        relocated times).
    EventSkippedWarning
        Events that the tables leave out are unchanged.

    Notes
    -----
    Parameters and sizes are checked before the catalog is read. Options
    given as None take the value in `seis.locate.growclust.DEFAULTS`; see
    `seis.locate.growclust.relocate_tables()` for the inputs and options.

    The starting locations are the events' reference origins (the
    preferred one, else the last; depths in m below sea level); events
    without a time, latitude, longitude or depth there are left out with an
    `seis.locate.growclust.UnusableEventWarning`. Events are named by the
    tables' event ids (``x#2`` for the second event with id ``x``), as
    `seis.locate.catalog_differential_times()` names them.

    Event tables in give event tables (`seis.core.tables.EventTables`)
    with the new origins, not the result table of
    `seis.locate.growclust.relocate_tables()`: the cluster, cluster size, pair
    and differential-time counts and ``rms_p`` and ``rms_s`` of each event
    are in its new origin's comment. For the table call
    ``relocate_tables(events_table(catalog), ...)``, whose
    ``attrs["travel_time_grid"]`` also gives the 1D travel-time grid used.

    Without ``inplace``, ``catalog`` is not changed; an object result
    shares every unchanged object with ``catalog`` (the existing origins,
    picks, ... of every event), so a full copy is avoided. Deep-copy the
    result to edit those objects. Every result event has its own lists.

    Examples
    --------
    Relocate Hypoinverse locations with differential times computed from
    them (differential times depend on the origin times they are relative to):

    ```python
    import seis.locate.growclust as grow
    import seis.locate.hypoinverse as hypo
    from seis import examples, locate

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    dt = locate.catalog_differential_times(located)
    relocated = grow.relocate(located, ex.inventory, ex.model, differential_times=dt)
    print(relocated[0].preferred_origin().comments[0].text)  # GrowClust cluster 1 ...
    ```

    With a 3D velocity model, compute its travel-time grids with NonLinLoc
    first (``labels`` limits them to the stations the differential times
    use), then relocate on them with GrowClust3D:

    ```python
    import seis.locate.nonlinloc as nll
    from seis.core import channel_table, grid

    ex3 = examples.load("synthetic3d")
    dt3 = ex3.differential_times
    stations = dt3[["network", "station"]].drop_duplicates()
    used = channel_table(ex3.inventory).merge(stations)
    labels = set(map(grid.station_label, used.network, used.station, used.location))
    grids = nll.travel_time_grids(ex3.inventory, ex3.model, labels=sorted(labels))
    relocated = grow.relocate(
        ex3.catalog, ex3.inventory, differential_times=dt3, grids=grids
    )
    ```

    More in the [GrowClust guide](../user-guide/growclust.qmd).
    """
    # The original's and the binding's names name their replacement.
    reject_unknown("relocate", extra, _REPLACED)
    if isinstance(catalog, pd.DataFrame):
        raise TypeError(
            "catalog must be a Catalog, Event or event tables; for an events "
            "table (event_id, time, latitude, longitude, depth) use "
            "seis.locate.growclust.relocate_tables"
        )
    T.check_input(catalog, inplace=inplace)
    options = DEFAULTS.collect(locals(), _KEYWORDS + _GRID_KEYWORDS + _PYTHON_KEYWORDS)
    # Parameters and sizes are checked before anything is read or copied.
    velocity_model, config = _checked(options, velocity_model, grids, projection)
    _check_sizes(_n_events(catalog), None, len(differential_times), config)

    # GrowClust reads no picks, but the new origins carry the arrivals.
    tables = T.to_tables(catalog, read_picks=read_arrivals(catalog))
    channels = channel_table(stations)
    table = relocate_tables(
        _events(tables),
        channels,
        velocity_model,
        differential_times=differential_times,
        grids=grids,
        projection=projection,
        **options,
    )
    origins = origin_rows(table)
    arrivals = carried_arrivals(tables, origins, channels, PROGRAM)
    return T.output_results(
        catalog, tables, {"origins": origins, "arrivals": arrivals}, inplace=inplace
    )


__all__ = ["events_table", "origin_rows", "relocate"]
