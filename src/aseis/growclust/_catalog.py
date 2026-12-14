"""
Catalogs for :mod:`aseis.growclust`, on the shared event tables
(:mod:`aseis.core.tables`): ObsPy and obsplus pydantic catalogs and event
tables are read with :func:`aseis.core.tables.to_tables`, relocated with
:func:`aseis.growclust.relocate_tables`, and the results returned as new
preferred origins with :func:`aseis.core.tables.output_results`.
"""

from __future__ import annotations

import time as _time
from collections.abc import Mapping

import numpy as np
import pandas as pd

from aseis.core import tables as T
from aseis.core._keys import id_strings
from aseis.core._objects import event_keys
from aseis.core.select import preferred_origins
from aseis.core.stations import StationsLike, channel_table
from aseis.core.velocity import VelocityModel
from aseis.growclust.core import (
    _KEYWORDS,
    PROGRAM,
    _check_sizes,
    _config,
    relocate_tables,
)


def _events(tables: T.EventTables) -> pd.DataFrame:
    """
    The events table of :func:`relocate_tables` from event tables: each
    event's id and reference origin (:func:`aseis.core.select.preferred_origins`:
    the preferred origin, else the last), NaN or NaT where it has none.
    """
    ev = tables.events
    ref = preferred_origins(tables)
    pos = pd.Index(ref.index).get_indexer(ev["event_id"])
    given = pos >= 0

    def column(values, missing):
        values = np.asarray(values)
        out = np.full(len(ev), missing, dtype=values.dtype)
        out[given] = values[pos[given]]
        return out

    return pd.DataFrame(
        {
            "event_id": ev["event_id"].to_numpy(dtype=object),
            "time": column(
                ref["time"].to_numpy("datetime64[ns]"), np.datetime64("NaT", "ns")
            ),
            **{
                c: column(ref[c].to_numpy(np.float64), np.nan)
                for c in ("latitude", "longitude", "depth")
            },
        }
    )


def events_table(catalog) -> pd.DataFrame:
    """
    The events table of :func:`aseis.growclust.relocate_tables` for
    ``catalog`` (anything :func:`aseis.core.tables.to_tables` reads):
    ``event_id`` (the tables' event ids: an event's resource id, ``x#2``
    for the second event with id ``x``), ``time`` (``datetime64[ns]``),
    ``latitude``, ``longitude`` and ``depth`` (m below sea level) of each
    event's reference origin (the preferred one, else the last; NaN or NaT
    without one), in catalog order.
    """
    return _events(T.to_tables(catalog, read_picks=False))


def _positions(catalog, event_ids) -> np.ndarray:
    """
    The position in ``catalog`` of each event of its tables (``event_ids``),
    which leave out events they cannot read: for objects, the event whose
    table id (:func:`aseis.core._objects.event_keys`) it is; for a mapping
    of tables, the row of its ``events`` table with that id (their ids are
    unique), -1 for an event that only other tables name; for
    :class:`aseis.core.tables.EventTables`, the row itself (returned as
    given, nothing is left out).
    """
    if isinstance(catalog, T.EventTables):
        return np.arange(len(event_ids), dtype=np.int64)
    if T.object_kind(catalog) == "tables":
        given = catalog.get("events")
        if given is None:
            return np.full(len(event_ids), -1, dtype=np.int64)
        keys = id_strings(given["event_id"].reset_index(drop=True))
    else:
        keys = event_keys(T.events_of(catalog))
    pos = pd.Index(keys).get_indexer(event_ids).astype(np.int64)
    assert T.object_kind(catalog) == "tables" or (pos >= 0).all()
    return pos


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
    New ``origins`` rows (:func:`aseis.core.tables.new_rows`) of the
    relocated rows of a result table of :func:`relocate_tables`: the
    location (depth in m below sea level), ``depth_type`` "from
    location", the RMS residual as ``standard_error``, the bootstrap MAD
    uncertainties (horizontal and depth in m, time in s; NaN without
    them) and a comment with the cluster number and size and the pair and
    differential-time counts and residuals. Each becomes its event's
    preferred origin.
    """
    rows = table[table["relocated"].to_numpy()]
    h = rows["horizontal_uncertainty"].to_numpy(np.float64)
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
        depth_uncertainty=rows["depth_uncertainty"].to_numpy(np.float64),
        time_uncertainty=rows["time_uncertainty"].to_numpy(np.float64),
        comments=[_comment(r) for r in rows.itertuples(index=False)],
    )


def relocate(
    catalog,
    stations: StationsLike,
    differential_times: pd.DataFrame,
    velocity_model: VelocityModel | None = None,
    *,
    grids: Mapping | None = None,
    projection=None,
    min_cc: float | None = None,
    max_station_distance_km: float | None = None,
    max_rms: float | None = None,
    min_pair_cc: float | None = None,
    min_cc_keep: float | None = None,
    min_good: int | None = None,
    p_only: bool | None = None,
    n_bootstrap: int | None = None,
    min_ray_parameter: float | None = None,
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
    output: str | None = None,
    inplace: bool = False,
    return_results: bool = False,
    **replaced,
):
    """
    Relocate a catalog with GrowClust (Trugman & Shearer, 2017) or, with a
    projection or travel-time grids, GrowClust3D (Trugman et al., 2023),
    rewritten in Rust.

    Parameters
    ----------
    catalog
        An ObsPy or obsplus pydantic ``Catalog`` (or ``Event``) or event
        tables (:class:`aseis.core.tables.EventTables`, or a mapping of
        table names to DataFrames). The starting locations are the
        events' reference origins (the preferred one, else the last; depths
        in m below sea level); events without a time, latitude or longitude
        there are left out with an :class:`UnusableEventWarning`. Events
        are named by the tables' event ids (``x#2`` for the second event
        with id ``x``), as :func:`aseis.core.relative.catalog_differential_times`
        names them. For a plain events table use
        :func:`aseis.growclust.relocate_tables`.
    stations
        An ObsPy Inventory or a station or channel table (elevations in
        m); see :func:`aseis.growclust.relocate_tables`.
    differential_times, velocity_model, grids, projection
        Those of :func:`aseis.growclust.relocate_tables` (``cc`` is the
        correlation GrowClust reads; ``weight`` is optional and not read).
    min_cc, max_station_distance_km, max_rms, ..., shallow
        The algorithm parameters of :func:`aseis.growclust.relocate_tables`;
        None takes the default in :data:`aseis.growclust.DEFAULTS`.
    output
        ``"pydantic"``, ``"obspy"`` or ``"tables"``; None (default) returns
        the kind of ``catalog`` (:func:`aseis.core.tables.check_output`).
        ``"tables"`` returns event tables
        (:class:`aseis.core.tables.EventTables`) with the new origins, not
        the result table of :func:`aseis.growclust.relocate_tables`: the
        cluster, cluster size, pair and differential-time counts and
        ``rms_p``/``rms_s`` of each event are in its new origin's comment,
        and per result row in ``results["events"]`` with
        ``return_results`` (``catalog_index`` names the event); for the
        table call ``relocate_tables(events_table(catalog), ...)``.
    inplace
        Add the origins to the events of ``catalog`` (of the output's kind)
        and return it. Otherwise (default) ``catalog`` is not changed; an
        object output of the input's kind shares every unchanged object
        with ``catalog`` (the existing origins, picks, ... of every event),
        so a full copy is avoided: results share unchanged objects with the
        input; deepcopy to edit them. Every output event has its own lists.
    return_results
        Also return the binding's result dict (see
        :func:`aseis.growclust.relocate_arrays`; depths in km) with
        ``catalog_index`` (the position in ``catalog`` of the event of each
        result row: for a mapping of tables, the row of its ``events``
        table, -1 for an event only other tables name; events the tables
        leave out have none) and ``timings``
        (seconds: ``catalog`` (reading the tables), ``collect``,
        ``tables``, ``rust`` and ``output``, which replaces the former
        ``copy`` and ``attach``).

    Parameters and sizes are checked before the catalog is read.

    Returns
    -------
    The catalog in which every relocated event (part of a cluster of two
    or more) has a new preferred origin (depth in m below sea level) with
    the cluster number, size, data counts and residuals in a comment, the
    RMS residual as ``quality.standard_error`` and, with enough bootstrap
    resamples, the MAD uncertainties (horizontal in ``origin_uncertainty``,
    depth and time errors). Other events keep their origins. With
    ``return_results``, a tuple ``(catalog, results)``. GrowClust's own
    warnings subclass :class:`aseis.growclust.GrowClustWarning` and, where
    one exists, the shared kind of :mod:`aseis.core.warnings`. Reading the
    catalog (:func:`aseis.core.tables.to_tables`) raises shared warnings
    that are not GrowClust's: objects that repeat a resource id within an
    event are used once (``DuplicateWarning``), times outside
    ``datetime64[ns]`` of objects GrowClust does not use are dropped
    (the shared ``TimeOutOfRangeWarning``, not
    :class:`aseis.growclust.TimeOutOfRangeWarning`, which is for relocated
    times), and events that the tables leave out are unchanged
    (``EventSkippedWarning``).
    """
    if replaced:
        # The former names and the binding's names name their replacement.
        _config(replaced, True)
    if isinstance(catalog, pd.DataFrame):
        raise TypeError(
            "catalog must be a Catalog, Event or event tables; for an events "
            "table (event_id, time, latitude, longitude, depth) use "
            "aseis.growclust.relocate_tables"
        )
    output = T.check_output(output, source=catalog, inplace=inplace)
    options = {k: v for k, v in locals().items() if k in _KEYWORDS}
    if (velocity_model is None) == (grids is None):
        raise ValueError("give either a velocity_model or grids")
    # Parameters and sizes are checked before anything is read or copied.
    config = _config(
        options, grids is not None or projection is not None, grids is not None
    )
    _check_sizes(_n_events(catalog), None, len(differential_times), config)

    tic = _time.perf_counter()
    tables = T.to_tables(catalog, read_picks=False)
    events = _events(tables)
    stas = channel_table(stations)
    convert = _time.perf_counter() - tic
    table, results = relocate_tables(
        events,
        stas,
        differential_times,
        velocity_model,
        grids=grids,
        projection=projection,
        return_results=True,
        **options,
    )
    results["catalog_index"] = _positions(catalog, events["event_id"])[
        results["catalog_index"]
    ]
    timings = results["timings"]
    timings["catalog"] = convert
    tic = _time.perf_counter()
    out = T.output_results(
        catalog, tables, {"origins": origin_rows(table)}, output=output, inplace=inplace
    )
    timings["output"] = _time.perf_counter() - tic
    return (out, results) if return_results else out


__all__ = ["events_table", "origin_rows", "relocate"]
