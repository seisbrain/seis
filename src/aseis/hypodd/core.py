"""Double-difference relocation with the HypoDD rewrite."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from numpy.lib.array_utils import byte_bounds

from aseis._aseis import hypodd as _hypodd
from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.params import Defaults
from aseis.core.relative import check_differential_times
from aseis.core.stations import StationsLike
from aseis.core.velocity import check_layered_model, layered_model, require_1d
from aseis.hypodd import io
from aseis.hypodd._catalog import (
    SKIPPED,
    THREE_D_ALTERNATIVE,
    Dropped,
    Inputs,
    catalog_picks,
    collect,
    differential_time_columns,
    dt_frame,
    model_columns,
    model_path,
    results,
)
from aseis.hypodd._warnings import (
    HypoddWarning,
    NotRelocatedWarning,
)

#: Defaults of the parameters left ``None``, from the Rust crate: ph2dt's
#: under ``"ph2dt"``, hypoDD's at the top level, with the default
#: iteration sets for cross-correlation, catalog and both kinds of data as
#: ``iterations_cc``, ``iterations_ct`` and ``iterations_both`` ((n, 10)
#: arrays). ``solver`` ("lsqr") is the default of
#: :func:`relocate_arrays` only: :func:`relocate` and :func:`relocate_tables`
#: choose by the number of events (SVD up to ``auto_svd_events``, else
#: LSQR) when ``solver`` is None.
DEFAULTS = Defaults(
    {
        **_hypodd.DEFAULTS,
        # Catalog API: use catalog differential times.
        "use_catalog": True,
        # Catalog API: solver=None takes SVD up to this many events, else
        # LSQR. SVD time grows with the cube of the number of events: on one
        # core, with the default 12 iterations, a synthetic catalog took 2.4
        # s at 50 events, 10 s at 100 and 88 s at 200, against 0.2 to 0.7 s
        # for LSQR (see the crate's PORTING.md).
        "auto_svd_events": 50,
    }
)

#: Largest inputs of a call (more are a ValueError, checked before
#: anything is allocated): rows of events, stations, picks, and
#: differential times of each kind (also the rows ph2dt keeps);
#: ``max_broadcast_rays``, the most rays of a :func:`travel_times` call
#: unless an input holds a value for every ray (broadcast inputs describe
#: many rays in little memory); ``max_svd_events``, the largest cluster
#: the SVD solver takes.
LIMITS = MappingProxyType(dict(_hypodd.LIMITS))

#: Meaning of the ``status`` codes of :func:`relocate_arrays` (0:
#: relocated), and of -1 in the tables of :func:`relocate_tables`.
STATUS = {SKIPPED: "skipped: incomplete origin", **_hypodd.EVENT_STATUS}

#: Meaning of the ``status`` codes of
#: :func:`catalog_differential_times_arrays` (0: linked).
PH2DT_STATUS = dict(_hypodd.PH2DT_STATUS)

#: Meaning of the ``status`` codes of the ``clusters`` table of
#: :func:`relocate_arrays` (0: relocated, 1: not selected by ``cluster``,
#: 2: failed, with the reason in its ``message``).
CLUSTER_STATUS = dict(_hypodd.CLUSTER_STATUS)

#: Columns of the iteration sets holding the type weights of
#: cross-correlation (WTCCP, WTCCS) and catalog (WTCTP, WTCTS) data.
_TYPE_WEIGHT_COLUMNS = {"cc": (1, 2), "ct": (5, 6)}

#: Columns of the per-event results of :func:`relocate_arrays`.
EVENT_RESULT_COLUMNS = (
    "status",
    "invalid_row",
    "cluster",
    "latitude",
    "longitude",
    "depth",
    "time",
    "x",
    "y",
    "z",
    "initial_x",
    "initial_y",
    "initial_z",
    "x_error",
    "y_error",
    "z_error",
    "time_error",
    "n_cc_p",
    "n_cc_s",
    "n_ct_p",
    "n_ct_s",
    "rms_cc",
    "rms_ct",
)


def catalog_differential_times_arrays(
    events: dict,
    stations: dict,
    picks: dict,
    *,
    min_weight: float | None = None,
    max_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    """
    Catalog differential times from absolute picks (ph2dt), on arrays.

    Parameters
    ----------
    events : dict
        ``id`` (int64), ``time`` (s), ``latitude``, ``longitude`` and ``depth`` (m).
    stations : dict
        ``latitude``, ``longitude`` and ``elevation`` (m).
    picks : dict
        ``event`` and ``station`` (rows of those tables, int64), ``time`` (travel time,
        s), ``weight`` and ``phase`` (0 for P, 1 for S).
    min_weight : float, default 0
        Picks with a smaller (non-negative) weight are not used (MINWGHT).
    max_distance : float, default 500000
        Largest station distance (m) from an event pair; must not be negative
        (MAXDIST).
    max_separation : float, default 10000
        Largest hypocentral separation (m) of a pair (MAXSEP).
    max_neighbors : int, default 10
        Strong neighbors linked to each event, nearest first (MAXNGH).
    min_links : int, default 8
        A neighbor is strong with at least ``max(min_links, min_observations)``
        observations (MINLNK).
    min_observations : int, default 8
        Pairs with fewer observations are dropped (MINOBS).
    max_observations : int, default 50
        Observations kept per pair, nearest stations first, flagged picks in addition
        (MAXOBS).

    Returns
    -------
    dict
        ``dt`` (columns event_1, event_2, station, travel_time_1, travel_time_2, weight,
        phase, and pick_1 and pick_2: the pick rows), ``outliers`` (differential times
        removed as too large for the separation), ``status`` (per event, see
        `PH2DT_STATUS`), ``invalid_row`` (the invalid pick of events with status
        3, else -1) and ``stats`` (counts and averages, as ph2dt.log reports them;
        separations in m).

    Notes
    -----
    Parameters left ``None`` take the value of ``DEFAULTS["ph2dt"]``. The tables are
    dicts of one-dimensional arrays; float64 and int64 arrays are used without copying.

    Each event scans its neighbors within ``max_separation`` m, nearest first, until
    ``max_neighbors`` of them are strong (at least ``max(min_links, min_observations,
    1)`` observations; weaker pairs are kept but not counted). Each pair gets the P and
    S travel time differences at common stations within ``max_distance`` m of the pair:
    those with a pick flagged by a negative weight always, the others from the station
    nearest the pair up to ``max_observations``. Pairs with fewer than
    ``min_observations`` are dropped. As in the original, both counts are of the
    observations a pair could take before the ``max_observations`` cap, so with
    ``min_observations`` above ``max_observations`` pairs keep fewer than
    ``min_observations``. Picks with weights below ``min_weight`` (but not negative) are
    not used.

    Following the user guide, delay times larger than the inter-event travel time at
    4000 m/s (P) or 2300 m/s (S) plus 0.5 s are removed as outliers. At most `LIMITS`
    ``["max_diff_times"]`` differential times and outliers are kept (a ValueError
    beyond).
    """
    return _hypodd.ph2dt(
        events,
        stations,
        picks,
        min_weight=min_weight,
        max_distance=max_distance,
        max_separation=max_separation,
        max_neighbors=max_neighbors,
        min_links=min_links,
        min_observations=min_observations,
        max_observations=max_observations,
        _debug_input_addresses=_debug_input_addresses,
    )


def _iterations(iterations) -> np.ndarray | None:
    if iterations is None:
        return None
    a = np.asarray(iterations, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("iterations must be a two-dimensional (n, 10) array")
    return a


def relocate_arrays(
    events: dict,
    stations: dict,
    velocity_model: xr.Dataset | str | os.PathLike,
    *,
    catalog_dt: dict | None = None,
    cross_dt: dict | None = None,
    phases: str | None = None,
    max_distance: float | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    min_pair_station_distance: float | None = None,
    max_pair_station_distance: float | None = None,
    max_gap: float | None = None,
    start: str | None = None,
    solver: str | None = None,
    remove_airquakes: bool | None = None,
    iterations=None,
    cluster: int | None = None,
    event_ids=None,
    lsqr_errors: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    """
    Relocate events with HypoDD's double-difference method, on arrays.

    Parameters
    ----------
    events : dict
        ``id`` (int64), ``time`` (s), ``latitude``, ``longitude``, ``depth`` (m below
        the top of ``velocity_model``), and optionally ``magnitude``,
        ``horizontal_error``, ``depth_error`` (m) and ``rms`` (s).
    stations : dict
        ``latitude``, ``longitude`` and ``elevation`` (m above the top of the model;
        stations below it are put on it).
    velocity_model : xarray.Dataset, str or PathLike
        1D model (`aseis.core.velocity.layered_model()`), or the path of a 1D
        model file (`aseis.io.as_velocity_model()`); its top is HypoDD's
        surface.
    catalog_dt : dict, optional
        Catalog differential times (dt.ct): ``event_1``, ``event_2``, ``station`` (rows
        of those tables), ``travel_time_1``, ``travel_time_2`` (s), ``weight`` and
        ``phase`` (0 for P, 1 for S).
    cross_dt : dict, optional
        Cross-correlation differential times (dt.cc): the same with ``dt`` (travel time
        1 minus 2) instead of the travel times, and an optional
        ``origin_time_correction`` (see Notes).
    phases : str, default "PS"
        Phases used: "P", "S" or "PS" (IPHA).
    max_distance : float, default 150000
        Largest station distance (m) from the events' centroid (DIST); negative is no
        limit, and 0 keeps no station.
    min_obs_cc : int, default 0
        Cross-correlation observations that link a pair into a cluster (OBSCC).
    min_obs_ct : int, default 8
        Catalog observations that link a pair into a cluster (OBSCT); with both kinds
        their sum is used, and 0 turns clustering off.
    min_pair_station_distance : float, default -9000 (off)
        Drop observations at stations nearer (m) to the pair; not positive is off
        (MINDS).
    max_pair_station_distance : float, default -9000 (off)
        Drop observations at stations farther (m) from the pair; not positive is off
        (MAXDS).
    max_gap : float, default -9 (off)
        Drop pairs whose stations leave a larger azimuthal gap (degrees); not positive
        is off (MAXGAP).
    start : str, default "catalog"
        Start from the "catalog" locations or the cluster "centroid" (ISTART).
    solver : str, default "lsqr"
        "svd" (location errors) or "lsqr" (ISOLV); clusters of more than
        ``LIMITS["max_svd_events"]`` events are a ValueError with SVD.
    remove_airquakes : bool, default True
        Remove events relocated above the model top; False resets their depth (IAQ).
    iterations : array_like, optional
        (n, 10) array of iteration sets (NITER, WTCCP, WTCCS, WRCC, WDCC, WTCTP, WTCTS,
        WRCT, WDCT, DAMP), as in hypoDD.inp but with the distance cutoffs WDCC and
        WDCT in m; by default
        ``DEFAULTS["iterations_<cc|ct|both>"]`` for the data given (see Notes).
    cluster : int, default 0
        Relocate only this cluster (1-based; 0 for all) (CID).
    event_ids : array_like, optional
        Relocate only these event ids (ID).
    lsqr_errors : bool, default False
        Report LSQR location errors (NaN otherwise); they are not comparable with
        hypoDD's.

    Returns
    -------
    dict
        Tables (dicts of arrays): ``events`` (one row per input event: ``status``, see
        `STATUS`; ``cluster``; the new ``latitude``, ``longitude``,
        ``depth`` (m below the top of the model) and ``time`` (s); offsets ``x``,
        ``y``, ``z`` (m east, north and down from the cluster centroid) and their
        initial values; errors ``x_error``, ``y_error``, ``z_error`` (m) and
        ``time_error`` (s); the numbers of differential times used and their RMS
        residuals (s); NaN for events not relocated), ``clusters`` (one row per cluster,
        largest first: ``number`` (1-based), ``n_events``, ``status`` (see
        `CLUSTER_STATUS`), the ``latitude``, ``longitude`` and ``depth`` (m) of
        its centroid (NaN unless relocated), and ``message``, why it failed or was not
        selected (empty if relocated)), ``stations`` (residuals per station),
        ``residuals`` (per differential time of the last iteration, with ``input_row``
        the row of its input table and ``kind`` 1 to 4 for cc P, cc S, ct P and ct S),
        ``iterations`` (the iteration log) and ``selection`` (counts of the data kept
        and dropped).

    Notes
    -----
    Parameters left ``None`` take the value of `DEFAULTS`. Give ``catalog_dt``,
    ``cross_dt`` or both. The tables are dicts of one-dimensional arrays; float64 and
    int64 arrays are used without copying.

    The ``origin_time_correction`` of ``cross_dt`` is subtracted from ``dt``; NaN is
    unknown (-999 in dt.cc), and such rows are dropped, as hypoDD drops them.

    In ``iterations`` a cutoff (WRCC, WDCC, WRCT, WDCT) that is not positive is none,
    as -9 is in the user guide (the distance cutoffs are in m: -9 km is -9000). A type
    weight (WTCCP, WTCCS, WTCTP, WTCTS) of -9, which the user guide calls "data not
    used", is read as -999, as the original program reads it: a weight of 999
    (negative weights are used with their magnitude), with the data removed only in a
    set with a residual cutoff. Use 0 to leave a type of data out of a set.
    `relocate()` and `relocate_tables()` warn of a -9 type weight for data that
    are given. Warnings and errors name a set by its row counted from 1 ("iteration set
    2" is the second row); no result holds a set number.

    The LSQR error estimates of ``lsqr_errors`` are not comparable with hypoDD's (see
    the crate's PORTING.md).

    ``message`` is a pyarrow string array, as text is in every aseis array result:
    ``pd.array(m, dtype="str")`` gives pandas strings, ``m.to_pylist()`` a list and
    ``m[i].as_py()`` one ``str``; a pyarrow scalar never equals a ``str``.
    """
    top, vp, vs = model_columns(model_path(velocity_model))
    return _hypodd.relocate(
        events,
        stations,
        top,
        vp,
        vs,
        catalog_dt=catalog_dt,
        cross_dt=cross_dt,
        phases=phases,
        max_distance=max_distance,
        min_obs_cc=min_obs_cc,
        min_obs_ct=min_obs_ct,
        min_pair_station_distance=min_pair_station_distance,
        max_pair_station_distance=max_pair_station_distance,
        max_gap=max_gap,
        start=start,
        solver=solver,
        remove_airquakes=remove_airquakes,
        iterations=_iterations(iterations),
        cluster=cluster,
        event_ids=None if event_ids is None else np.asarray(event_ids, dtype=np.int64),
        lsqr_errors=lsqr_errors,
        _debug_input_addresses=_debug_input_addresses,
    )


def _holds_every_ray(a: np.ndarray, n: int) -> bool:
    """Whether ``a`` holds a value for each of ``n`` rays in memory of its
    own: at least ``n`` values spanning at least ``n`` items of bytes
    (`numpy.lib.array_utils.byte_bounds()`). Broadcast axes, and
    overlapping windows such as those of ``sliding_window_view``, span
    less memory than they have values."""
    if a.size < n:
        return False
    low, high = byte_bounds(a)
    return high - low >= n * a.itemsize


def _ray_shape(arrays: list[np.ndarray]) -> tuple[int, ...]:
    """
    The broadcast shape of the `travel_times()` inputs (as given, before any
    conversion of their dtype), checked before anything is converted, broadcast,
    flattened or allocated: more than `LIMITS` ``["max_broadcast_rays"]`` rays are
    a ValueError unless an input holds a value for every ray in memory of its own, so
    that the outputs are bounded by the memory of the inputs (a grid of 2**13 sources by
    2**13 receivers is 2**26 rays from 2**14 values).
    """
    shape = np.broadcast_shapes(*(a.shape for a in arrays))
    n = math.prod(shape)
    limit = LIMITS["max_broadcast_rays"]
    if n > limit and not any(_holds_every_ray(a, n) for a in arrays):
        raise ValueError(
            f"the inputs broadcast to {n} rays ({shape}), more than "
            f"LIMITS['max_broadcast_rays'] ({limit}), and no input holds a "
            "value for every ray; trace them in chunks"
        )
    return shape


def travel_times(
    velocity_model: xr.Dataset | str | os.PathLike,
    phase,
    source_x,
    source_y,
    source_z,
    receiver_x,
    receiver_y,
    receiver_z,
) -> dict[str, np.ndarray]:
    """
    First-arrival rays through a layered model, as HypoDD traces them.

    Parameters
    ----------
    velocity_model : xarray.Dataset, str or PathLike
        1D model (`aseis.core.velocity.layered_model()`), layer tops in m below
        sea level, or the path of a 1D model file (`aseis.io.as_velocity_model()`).
    phase : str or array_like
        "P" or "S", or an array of them (or of the codes 0 and 1).
    source_x : array_like
        East offsets of the sources (m).
    source_y : array_like
        North offsets of the sources (m).
    source_z : array_like
        Depths of the sources (m below sea level).
    receiver_x : array_like
        East offsets of the receivers (m).
    receiver_y : array_like
        North offsets of the receivers (m).
    receiver_z : array_like
        Depths of the receivers (m below sea level; at elevation e m, -e).

    Returns
    -------
    dict of numpy.ndarray
        ``time`` (s), ``dtdx``, ``dtdy``, ``dtdz`` (derivatives of the time with respect
        to the source position, s/m), ``takeoff`` (degrees from the downward vertical),
        ``azimuth`` (degrees clockwise from north, from source to receiver) and
        ``refracted`` (True for a head wave), flat, in C order of the broadcast shape.

    Raises
    ------
    ValueError
        A 3D ``velocity_model`` (HypoDD supports 1D models only), or more than
        `LIMITS` ``["max_broadcast_rays"]`` rays, unless an input holds a value
        for every ray in memory of its own (broadcast and overlapping window views do
        not); checked on the inputs as given, before anything is converted or broadcast.

    Notes
    -----
    The first arrival is taken among the direct ray and the rays refracted along the
    layer tops below both ends. The arrays broadcast together (a source grid against a
    receiver grid, say).

    Unlike `relocate()`, sources are not moved off layer tops or down to 10 m,
    and receivers below the top of the model are not raised to it; a receiver below a
    layer top that is faster than the layers beneath it (a borehole under a velocity
    inversion) may have a faster refracted path that is not considered. HypoDD itself
    never traces such paths, because it raises stations below the top of the model to
    the top.
    """
    velocity_model = model_path(velocity_model)
    require_1d(velocity_model, "HypoDD", THREE_D_ALTERNATIVE)
    model = check_layered_model(velocity_model)
    # As given (no dtype conversion, so no copy of an array): the check
    # comes first.
    given = (source_x, source_y, source_z, receiver_x, receiver_y, receiver_z)
    *coords, ph = (np.asarray(v) for v in (*given, phase))
    shape = _ray_shape([*coords, ph])
    coords = [c.astype(np.float64, copy=False) for c in coords]
    if ph.dtype.kind in "UST" or ph.dtype == object:
        ph = io._phase_codes(ph.ravel()).reshape(ph.shape)
    else:
        ph = ph.astype(np.int64, copy=False)
    # Flattened as views where the strides allow (a 1-D or fully broadcast
    # input); otherwise copied, which _ray_shape bounded.
    coords = [np.broadcast_to(c, shape).reshape(-1) for c in coords]
    ph = np.broadcast_to(ph, shape).reshape(-1)
    return _hypodd.travel_times(
        model["depth"].values,
        model["vp"].values,
        model["vs"].values,
        ph,
        *coords,
    )


#: Keywords of the ph2dt step.
_PH2DT_KEYWORDS = tuple(_hypodd.DEFAULTS["ph2dt"])

#: The ph2dt keywords that only ph2dt uses (``max_distance`` is also
#: hypoDD's DIST).
_PH2DT_ONLY = tuple(k for k in _PH2DT_KEYWORDS if k != "max_distance")


def _empty_events() -> dict[str, np.ndarray]:
    empty = np.zeros(0)
    return {
        "id": np.zeros(0, np.int64),
        **dict.fromkeys(("time", "latitude", "longitude", "depth"), empty),
    }


def _empty_stations() -> dict[str, np.ndarray]:
    return dict.fromkeys(("latitude", "longitude", "elevation"), np.zeros(0))


def catalog_differential_times(
    catalog,
    stations: StationsLike,
    velocity_model: xr.Dataset | str | os.PathLike | None = None,
    *,
    min_weight: float | None = None,
    max_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
) -> pd.DataFrame:
    """
    Catalog differential times of a catalog's picks, selected by ph2dt.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        The events, with their reference origins and picks (see Notes).
    stations : Inventory or DataFrame
        Station coordinates (see Notes).
    velocity_model : xarray.Dataset, str or PathLike, optional
        A 1D model, or the path of a 1D model file
        (`aseis.io.as_velocity_model()`); only its top is used, as the datum of
        the depths; by default sea level.
    min_weight : float, default 0
        Picks with a smaller (non-negative) weight are not used (MINWGHT).
    max_distance : float, default 500000
        Largest station distance (m) from an event pair; must not be negative
        (MAXDIST).
    max_separation : float, default 10000
        Largest hypocentral separation (m) of a pair (MAXSEP).
    max_neighbors : int, default 10
        Strong neighbors linked to each event, nearest first (MAXNGH).
    min_links : int, default 8
        A neighbor is strong with at least ``max(min_links, min_observations)``
        observations (MINLNK).
    min_observations : int, default 8
        Pairs with fewer observations are dropped (MINOBS).
    max_observations : int, default 50
        Observations kept per pair, nearest stations first, flagged picks in addition
        (MAXOBS).

    Returns
    -------
    pandas.DataFrame
        The differential time table of `aseis.core.relative`
        (`aseis.core.relative.DT_ALL_COLUMNS`: ``event_id_1``, ``event_id_2`` (the
        event ids of `aseis.core.tables.to_tables()`), ``network``, ``station``,
        ``phase``, ``dt`` (travel time at event 1 minus at event 2, s), ``weight``
        (ph2dt's (|w1| + |w2|) / 2 of the two picks, as in
        `aseis.core.relative.catalog_differential_times()`; never negative), ``cc``
        (NaN: no correlation) and ``kind`` ("ct")) with the columns ``pick_id_1``,
        ``pick_id_2``, ``travel_time_1`` and ``travel_time_2`` (s) added.
        `catalog_differential_times_arrays()` gives the raw arrays.

    Warns
    -----
    EventSkippedWarning
        Events without a complete origin, skipped.
    MissingStationWarning
        Picks at stations not in ``stations``, dropped.
    PickWeightChangeWarning
        Once per session, when pick weights differ from the rule before.

    Notes
    -----
    Parameters left ``None`` take the value of ``DEFAULTS["ph2dt"]``; they are checked
    before the catalog is read. The pairs are chosen as HypoDD's ph2dt chooses them (see
    `catalog_differential_times_arrays()`); the table is that of
    `aseis.core.relative.catalog_differential_times()`, which pairs every two events
    within a distance instead.

    ``catalog`` is anything `aseis.core.tables.to_tables()` reads (an ObsPy or
    obsplus pydantic Catalog or Event, or event tables); ``stations`` an Inventory
    (station or channel level) or a DataFrame with network, station, latitude, longitude
    and elevation (m), or a `aseis.core.stations.channel_table()`. Each station
    takes the coordinates of its first channel (HypoDD has one position per station
    code). The P and S picks (`aseis.core.select.phase_picks()`; the first per
    event, station and phase) of events with a complete reference origin (preferred,
    else last) at known stations are paired.

    A pick's a-priori weight w is the ``time_weight`` of its arrival at the reference
    origin where that is finite, else 1 (the rule of `aseis.core.relative`). As in
    ph2dt (OFR 01-113), a negative weight flags a pick to use always, with the weight
    |w|.

    Examples
    --------
    Choose the pairs once and reuse them:

    ```python
    import aseis.hypodd as hdd
    import aseis.hypoinverse as hypo
    from aseis import examples

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    dt = hdd.catalog_differential_times(located, ex.inventory, max_separation=8000.0)
    relocated = hdd.relocate(located, ex.inventory, ex.model, catalog_dt=dt)
    print(len(dt), "differential times")  # 1440
    ```

    More in the [HypoDD guide](../user-guide/hypodd.qmd).
    """
    options: dict[str, Any] = {
        "min_weight": min_weight,
        "max_distance": max_distance,
        "max_separation": max_separation,
        "max_neighbors": max_neighbors,
        "min_links": min_links,
        "min_observations": min_observations,
        "max_observations": max_observations,
    }
    model = model_path(velocity_model)
    if model is None:
        model = layered_model([0.0], [6000.0], [3500.0])
    model_columns(model)
    _hypodd.check_ph2dt_params(**options)
    inputs = collect(catalog, stations, model)
    cols, picks = catalog_picks(inputs)
    out = catalog_differential_times_arrays(
        inputs.events, inputs.stations, cols, **options
    )
    return dt_frame(out["dt"], picks, cols["time"])


#: Columns of :func:`relocate_tables` (the names of the origins table of
#: :mod:`aseis.core.tables` where they exist; depths and spatial
#: uncertainties in m; the uncertainties are 95% half-widths, see
#: :func:`relocate_tables`).
ORIGIN_COLUMNS = (
    "event_id",
    "time",
    "latitude",
    "longitude",
    "depth",
    "horizontal_uncertainty",
    "min_horizontal_uncertainty",
    "max_horizontal_uncertainty",
    "azimuth_max_horizontal_uncertainty",
    "depth_uncertainty",
    "time_uncertainty",
    "relocated",
    "status",
    "reason",
    "cluster",
    "n_dt_p",
    "n_dt_s",
    "n_cc_p",
    "n_cc_s",
    "n_ct_p",
    "n_ct_s",
    "rms_cc",
    "rms_ct",
)

#: Keywords of :func:`relocate_tables` and :func:`relocate` (besides
#: ``inplace``): the data, ph2dt
#: (:func:`catalog_differential_times`), and hypoDD
#: (:func:`relocate_arrays`). ``max_distance`` goes to both programs.
_KEYWORDS = (
    "catalog_dt",
    "cross_dt",
    "use_catalog",
    *_PH2DT_KEYWORDS,
    "phases",
    "min_obs_cc",
    "min_obs_ct",
    "min_pair_station_distance",
    "max_pair_station_distance",
    "max_gap",
    "start",
    "solver",
    "remove_airquakes",
    "iterations",
    "lsqr_errors",
)


def _check(opt: dict, velocity_model: xr.Dataset) -> bool:
    """
    Raise TypeError or ValueError for invalid parameters (calls of the
    programs without data and checks of the tables given), before the
    catalog is read. Returns ``use_catalog``.
    """
    use_catalog = bool(DEFAULTS.value("use_catalog", opt["use_catalog"]))
    if not use_catalog and opt["cross_dt"] is None:
        raise ValueError("give cross_dt or use catalog differential times")
    model_columns(velocity_model)
    for name in ("catalog_dt", "cross_dt"):
        if opt[name] is not None:
            check_differential_times(opt[name])
    if use_catalog and opt["catalog_dt"] is None:
        _hypodd.check_ph2dt_params(**{k: opt[k] for k in _PH2DT_KEYWORDS})
    else:
        unused = [k for k in _PH2DT_ONLY if opt[k] is not None]
        if unused:
            aw.warn(
                HypoddWarning,
                f"{', '.join(unused)} not used: the ph2dt parameters apply only "
                "when the catalog differential times are made from the picks, "
                + ("not to catalog_dt" if use_catalog else "and use_catalog=False"),
            )
    if opt["solver"] is not None and opt["solver"] not in ("svd", "lsqr"):
        raise ValueError(f"solver must be 'svd' or 'lsqr', not {opt['solver']!r}")
    empty = np.zeros(0)
    no_dt = {
        "event_1": np.zeros(0, np.int64),
        "event_2": np.zeros(0, np.int64),
        "station": np.zeros(0, np.int64),
        "phase": np.zeros(0, np.int64),
        "dt": empty,
        "weight": empty,
    }
    relocate_arrays(
        _empty_events(),
        _empty_stations(),
        velocity_model,
        cross_dt=no_dt,
        **_hypodd_options(opt, opt["solver"]),
    )
    kinds = ["cc"] * (opt["cross_dt"] is not None) + ["ct"] * use_catalog
    _warn_type_weights(opt["iterations"], kinds)
    return use_catalog


def _warn_type_weights(iterations, kinds: list[str]) -> None:
    """A `HypoddWarning` for type weights of -9 of the data
    ``kinds`` given ("cc", "ct") in valid iteration sets (see
    `relocate_arrays()`); those of data not given do nothing. Sets are
    numbered from 1, as in the errors of the Rust crate."""
    if iterations is None:
        return
    columns = [c for k in kinds for c in _TYPE_WEIGHT_COLUMNS[k]]
    table = _iterations(iterations)
    assert table is not None  # (iterations is not None)
    weights = table[:, columns]
    sets = np.flatnonzero((weights == -9).any(axis=1))
    if len(sets):
        aw.warn(
            HypoddWarning,
            f"iteration set(s) {', '.join(str(i + 1) for i in sets)} give a type "
            "weight (WTCCP, WTCCS, WTCTP or WTCTS) of -9, which the user guide "
            "calls 'data not used' but hypoDD reads as -999: those data weigh "
            "999 (and are removed only in a set with a residual cutoff). Give "
            "0 to leave them out of a set",
        )


def _hypodd_options(opt: dict, solver: str | None) -> dict:
    keys = _KEYWORDS[_KEYWORDS.index("phases") :]
    return {k: opt[k] for k in keys} | {
        "max_distance": opt["max_distance"],
        "solver": solver,
    }


def _run(
    catalog,
    stations: StationsLike,
    velocity_model,
    options: dict,
    keep_picks: bool = False,
):
    """Collect, relocate and tabulate; see `relocate_tables()`. Returns the
    inputs and the table. The picks are read only for ph2dt, or when
    ``keep_picks`` (an output built from the tables)."""
    opt: dict[str, Any] = dict.fromkeys(_KEYWORDS) | options
    velocity_model = model_path(velocity_model)
    use_catalog = _check(opt, velocity_model)
    ph2dt_picks = use_catalog and opt["catalog_dt"] is None
    inputs = collect(
        catalog, stations, velocity_model, read_picks=ph2dt_picks or keep_picks
    )
    n = len(inputs.event_ids)
    solver = opt["solver"]
    if solver is None:
        solver = "svd" if n <= DEFAULTS["auto_svd_events"] else "lsqr"
    elif solver == "svd" and n > LIMITS["max_svd_events"]:
        raise ValueError(
            f"solver='svd' takes at most {LIMITS['max_svd_events']} events "
            f"(its time grows with the cube of the number of events); there "
            f"are {n}: use solver='lsqr'"
        )
    dropped = Dropped()
    catalog_dt = None
    if ph2dt_picks:
        cols, _ = catalog_picks(inputs)
        out = catalog_differential_times_arrays(
            inputs.events,
            inputs.stations,
            cols,
            **{k: opt[k] for k in _PH2DT_KEYWORDS},
        )
        catalog_dt = {
            k: v for k, v in out["dt"].items() if k not in ("pick_1", "pick_2")
        }
    elif use_catalog:
        catalog_dt, d = differential_time_columns(opt["catalog_dt"], inputs, "ct")
        dropped = dropped.add(d)
    cross_dt = None
    if opt["cross_dt"] is not None:
        cross_dt, d = differential_time_columns(opt["cross_dt"], inputs, "cc")
        dropped = dropped.add(d)
    dropped.warn()
    result = relocate_arrays(
        inputs.events,
        inputs.stations,
        velocity_model,
        catalog_dt=catalog_dt,
        cross_dt=cross_dt,
        **_hypodd_options(opt, solver),
    )
    return inputs, _origin_frame(inputs, result)


def _origin_frame(inputs: Inputs, result: dict) -> pd.DataFrame:
    """One row per event of the tables: the relocated origins, and the
    reference origins of the events not relocated."""
    n = len(inputs.all_ids)
    ev = result["events"]
    rows = inputs.rows
    status = np.full(n, SKIPPED, dtype=np.int64)
    status[rows] = ev["status"]
    ok = status == 0
    cluster = np.full(n, -1, dtype=np.int64)
    cluster[rows] = ev["cluster"]
    messages = dict(
        zip(
            result["clusters"]["number"].tolist(),
            result["clusters"]["message"].to_pylist(),
            strict=True,
        )
    )
    reason = list(inputs.reasons)
    for k, r in enumerate(rows):
        s, c = int(ev["status"][k]), int(ev["cluster"][k])
        if s:
            reason[r] = STATUS[s] + (f": {messages[c]}" if messages.get(c) else "")

    def spread(values, fill=np.nan, dtype=np.float64):
        out = np.full(n, fill, dtype=dtype)
        out[rows] = values
        return out

    ex, ey = spread(ev["x_error"]), spread(ev["y_error"])
    moved = ev["status"] == 0
    start = inputs.start
    time = start["time"].copy()
    time[rows[moved]] = np.round(ev["time"][moved] * 1e9).astype(np.int64)
    lat, lon = start["latitude"].copy(), start["longitude"].copy()
    depth = start["depth"].copy()
    lat[rows[moved]] = ev["latitude"][moved]
    lon[rows[moved]] = ev["longitude"][moved]
    depth[rows[moved]] = ev["depth"][moved] + inputs.datum
    frame = pd.DataFrame(
        {
            "event_id": pd.array(inputs.all_ids.astype(str), dtype="str"),
            "time": time.view("datetime64[ns]"),
            "latitude": lat,
            "longitude": lon,
            "depth": depth,
            "horizontal_uncertainty": np.fmax(ex, ey),
            "min_horizontal_uncertainty": np.fmin(ex, ey),
            "max_horizontal_uncertainty": np.fmax(ex, ey),
            "azimuth_max_horizontal_uncertainty": np.where(
                np.isfinite(ex) & np.isfinite(ey), np.where(ex >= ey, 90.0, 0.0), np.nan
            ),
            "depth_uncertainty": spread(ev["z_error"]),
            "time_uncertainty": spread(ev["time_error"]),
            "relocated": ok,
            "status": status,
            "reason": pd.array(reason, dtype="str"),
            "cluster": cluster,
            "n_dt_p": spread(ev["n_cc_p"] + ev["n_ct_p"], 0, np.int64),
            "n_dt_s": spread(ev["n_cc_s"] + ev["n_ct_s"], 0, np.int64),
            **{
                k: spread(ev[k], 0, np.int64)
                for k in ("n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s")
            },
            "rms_cc": spread(ev["rms_cc"]),
            "rms_ct": spread(ev["rms_ct"]),
        }
    )
    failed = [
        f"{inputs.event_ids[k]} ({reason[r]})"
        for k, r in enumerate(rows)
        if ev["status"][k] != 0
    ]
    aw.warn_events(
        NotRelocatedWarning,
        "not relocated",
        failed,
    )
    return frame


def relocate_tables(
    catalog,
    stations: StationsLike,
    velocity_model: xr.Dataset | str | os.PathLike,
    *,
    catalog_dt: pd.DataFrame | None = None,
    cross_dt: pd.DataFrame | None = None,
    use_catalog: bool | None = None,
    min_weight: float | None = None,
    max_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
    phases: str | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    min_pair_station_distance: float | None = None,
    max_pair_station_distance: float | None = None,
    max_gap: float | None = None,
    start: str | None = None,
    solver: str | None = None,
    remove_airquakes: bool | None = None,
    iterations: Sequence[Sequence[float]] | None = None,
    lsqr_errors: bool | None = None,
) -> pd.DataFrame:
    """
    Relocate events with HypoDD's double-difference method into a table.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        The events, with their reference origins and picks (see Notes).
    stations : Inventory or DataFrame
        Station coordinates (see Notes).
    velocity_model : xarray.Dataset, str or PathLike
        1D model (`aseis.core.velocity.layered_model()`), layer tops in m below
        sea level, or the path of a 1D model file
        (`aseis.io.as_velocity_model()`); its top is HypoDD's surface.
    catalog_dt : DataFrame, optional
        Catalog differential times (dt.ct), an `aseis.core.relative` table; by
        default made from the picks by ph2dt.
    cross_dt : DataFrame, optional
        Cross-correlation differential times (dt.cc), in the same table format.
    use_catalog : bool, default True
        Use catalog times; False relocates with ``cross_dt`` alone (IDAT).
    min_weight : float, default 0
        Picks with a smaller (non-negative) weight are not used (MINWGHT).
    max_distance : float, default 150000
        Largest station distance (m) from the events' centroid (DIST); negative is no
        limit. When ph2dt runs, a value given also sets MAXDIST (default 500000).
    max_separation : float, default 10000
        Largest hypocentral separation (m) of a pair (MAXSEP).
    max_neighbors : int, default 10
        Strong neighbors linked to each event, nearest first (MAXNGH).
    min_links : int, default 8
        A neighbor is strong with at least ``max(min_links, min_observations)``
        observations (MINLNK).
    min_observations : int, default 8
        Pairs with fewer observations are dropped (MINOBS).
    max_observations : int, default 50
        Observations kept per pair, nearest stations first, flagged picks in addition
        (MAXOBS).
    phases : str, default "PS"
        Phases used: "P", "S" or "PS" (IPHA).
    min_obs_cc : int, default 0
        Cross-correlation observations that link a pair into a cluster (OBSCC).
    min_obs_ct : int, default 8
        Catalog observations that link a pair into a cluster (OBSCT); with both kinds
        their sum is used, and 0 turns clustering off.
    min_pair_station_distance : float, default -9000 (off)
        Drop observations at stations nearer (m) to the pair; not positive is off
        (MINDS).
    max_pair_station_distance : float, default -9000 (off)
        Drop observations at stations farther (m) from the pair; not positive is off
        (MAXDS).
    max_gap : float, default -9 (off)
        Drop pairs whose stations leave a larger azimuthal gap (degrees); not positive
        is off (MAXGAP).
    start : str, default "catalog"
        Start from the "catalog" locations or the cluster "centroid" (ISTART).
    solver : str, optional
        "svd" (location errors; at most 200 events) or "lsqr" (ISOLV); by default SVD up
        to 50 events, else LSQR.
    remove_airquakes : bool, default True
        Remove events relocated above the model top; False resets their depth (IAQ).
    iterations : array_like, optional
        Iteration sets, an (n, 10) array (NSET and the iteration lines; see
        `relocate_arrays()`); by default for the data given.
    lsqr_errors : bool, default False
        Report LSQR location errors (NaN otherwise); they are not comparable with
        hypoDD's.

    Returns
    -------
    pandas.DataFrame
        One row per event of the catalog's tables, in their order
        (`ORIGIN_COLUMNS`): ``event_id`` (as `aseis.core.tables.to_tables()`
        gives it); the ``time``, ``latitude``, ``longitude`` and ``depth`` (m below sea
        level), relocated where ``relocated`` is True and the reference origin's
        otherwise (missing without one); the location errors when the solver gives them
        (SVD, or LSQR with ``lsqr_errors``), each 1.96 standard deviations, the
        half-width of a 95% confidence interval (HypoDD's EX, EY, EZ: the diagonal of
        the solution covariance times the variance of the weighted residuals, 1.96 found
        by black-box comparison; with LSQR its standard errors times 1.96, which the
        user guide calls not meaningful), relative to the other events of the cluster,
        not absolute: ``horizontal_uncertainty`` (m, the larger of the east and north
        errors, with the min, max and azimuth of the max), ``depth_uncertainty`` (m) and
        ``time_uncertainty`` (s). The same column of `aseis.growclust` holds a
        bootstrap MAD, not a 95% half-width; `relocate()` writes these errors with
        ``confidence_level`` 95. Then ``relocated``, ``status`` (see
        `STATUS`; -1 for events skipped for an incomplete origin) and
        ``reason`` (empty for relocated events); the ``cluster`` (-1 when none); the
        numbers of P and S differential times used, all data (``n_dt_p``, ``n_dt_s``, as
        in `aseis.growclust`) and by kind (``n_cc_p``, ``n_cc_s``
        cross-correlation, ``n_ct_p``, ``n_ct_s`` catalog); and their rms residuals by
        kind (s; ``rms_cc``, ``rms_ct``). `relocate_arrays()` gives the raw arrays.

    Raises
    ------
    TypeError
        A keyword that the function does not take, or a ``velocity_model`` that is not
        an `xarray.Dataset`.
    ValueError
        Invalid parameters or tables (checked before the catalog is read), such as a
        negative ``max_distance`` when ph2dt runs, or ``solver="svd"`` with more than
        ``LIMITS["max_svd_events"]`` events; a 3D ``velocity_model`` (HypoDD supports
        1D models only; `aseis.growclust.relocate()` takes travel-time grids
        of 3D ones).

    Warns
    -----
    EventSkippedWarning
        Events without a complete origin, skipped (named in one warning).
    MissingStationWarning
        Picks and differential times at stations without coordinates, dropped.
    DataDroppedWarning
        Differential times of unknown events, dropped, and those of ``catalog_dt`` and
        ``cross_dt`` with a negative weight (hypoDD uses no weight below 1e-5, as the
        original does).
    NotRelocatedWarning
        Events HypoDD does not relocate (named in one warning).
    PickWeightChangeWarning
        Once per session, when pick weights differ from the rule before (also a
        ``FutureWarning``).
    HypoddWarning
        A type weight of -9 in ``iterations`` for data that are given: hypoDD reads it
        as -999, a weight of 999, not "data not used" (see `relocate_arrays()`).
        Also ph2dt keywords given with ``catalog_dt`` or ``use_catalog=False``, which do
        not use them.

    Notes
    -----
    Parameters left ``None`` take the value of `DEFAULTS`. They are checked before
    the catalog is read.

    ``catalog`` is anything `aseis.core.tables.to_tables()` reads: an ObsPy or
    obsplus pydantic Catalog or Event, or event tables
    (`aseis.core.tables.EventTables`, or a mapping of table names to DataFrames,
    e.g. ``{"events": events, "origins": origins, "picks": picks}``;
    `aseis.hypodd.io.read_inputs()` gives one from HypoDD's files). The reference
    origins (preferred, else last) are the starting locations, and the P and S picks
    (`aseis.core.select.phase_picks()`) give the catalog differential times.

    ``stations`` is an Inventory (station or channel level), a DataFrame with network,
    station, latitude, longitude and elevation (m), or a
    `aseis.core.stations.channel_table()`. Each station takes the coordinates of its
    first channel. Events relocated above the top of ``velocity_model`` are air quakes,
    and stations below it are put on it.

    ``catalog_dt`` is the table of `catalog_differential_times()` or
    `aseis.core.relative.catalog_differential_times()` (event_id_1, event_id_2,
    network, station, phase, dt, weight). ``dt`` and ``weight`` are used; optional
    travel_time_1 and travel_time_2 columns must agree with dt; a ``kind`` column, where
    given, must be "ct". Rows with a weight below 1e-5 are not used, negative ones with
    a warning (the tables of aseis have none). In ``cross_dt`` dt is the travel time at
    event 1 minus at event 2, the ``weight`` column is the data weight (it may be the
    correlation coefficient), ``cc`` is not used and ``kind``, where given, must be
    "cc".

    The ph2dt parameters (``min_weight``, ``max_separation``, ``max_neighbors``,
    ``min_links``, ``min_observations``, ``max_observations``, and ``max_distance`` as
    MAXDIST) apply when the catalog differential times are made here, as in
    `catalog_differential_times()`; with ``catalog_dt`` or ``use_catalog=False``
    they are not used, with a warning. A negative ``max_distance`` is a ValueError when
    ph2dt runs (it would keep no station); otherwise it is no limit for hypoDD, as the
    original reads DIST, and 0 keeps no station. The defaults, 500000 m and 150000 m,
    are the user guide's; `aseis.reference.hypodd` uses the same.

    ``solver=None`` takes SVD when there are at most ``DEFAULTS["auto_svd_events"]``
    (50) events, where it takes a few seconds and gives location errors, else LSQR. SVD
    time grows with the cube of the number of events; more than
    ``LIMITS["max_svd_events"]`` events with ``solver="svd"`` are a ValueError.

    All warnings subclass `HypoddWarning`; the skipped, missing-station and
    not-relocated kinds also the shared kinds of `aseis.core.warnings`. Objects
    that `aseis.core.tables.to_tables()` leaves out (repeated resource ids within an
    event, times out of range) are reported with its shared warnings, which are not
    `HypoddWarning`. The location errors are 1.96 sigma (95% confidence) relative
    errors within the cluster.
    """
    options = {k: v for k, v in locals().items() if k in _KEYWORDS}
    return _run(catalog, stations, velocity_model, options)[1]


def relocate(
    catalog,
    stations: StationsLike,
    velocity_model: xr.Dataset | str | os.PathLike,
    *,
    catalog_dt: pd.DataFrame | None = None,
    cross_dt: pd.DataFrame | None = None,
    use_catalog: bool | None = None,
    min_weight: float | None = None,
    max_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
    phases: str | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    min_pair_station_distance: float | None = None,
    max_pair_station_distance: float | None = None,
    max_gap: float | None = None,
    start: str | None = None,
    solver: str | None = None,
    remove_airquakes: bool | None = None,
    iterations: Sequence[Sequence[float]] | None = None,
    lsqr_errors: bool | None = None,
    inplace: bool = False,
):
    """
    Relocate a catalog with HypoDD's double-difference method.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        The events, with their reference origins and picks (see Notes).
    stations : Inventory or DataFrame
        Station coordinates (see Notes).
    velocity_model : xarray.Dataset, str or PathLike
        1D model (`aseis.core.velocity.layered_model()`), layer tops in m below
        sea level, or the path of a 1D model file
        (`aseis.io.as_velocity_model()`); its top is HypoDD's surface.
    catalog_dt : DataFrame, optional
        Catalog differential times (dt.ct), an `aseis.core.relative` table; by
        default made from the picks by ph2dt.
    cross_dt : DataFrame, optional
        Cross-correlation differential times (dt.cc), in the same table format.
    use_catalog : bool, default True
        Use catalog times; False relocates with ``cross_dt`` alone (IDAT).
    min_weight : float, default 0
        Picks with a smaller (non-negative) weight are not used (MINWGHT).
    max_distance : float, default 150000
        Largest station distance (m) from the events' centroid (DIST); negative is no
        limit. When ph2dt runs, a value given also sets MAXDIST (default 500000).
    max_separation : float, default 10000
        Largest hypocentral separation (m) of a pair (MAXSEP).
    max_neighbors : int, default 10
        Strong neighbors linked to each event, nearest first (MAXNGH).
    min_links : int, default 8
        A neighbor is strong with at least ``max(min_links, min_observations)``
        observations (MINLNK).
    min_observations : int, default 8
        Pairs with fewer observations are dropped (MINOBS).
    max_observations : int, default 50
        Observations kept per pair, nearest stations first, flagged picks in addition
        (MAXOBS).
    phases : str, default "PS"
        Phases used: "P", "S" or "PS" (IPHA).
    min_obs_cc : int, default 0
        Cross-correlation observations that link a pair into a cluster (OBSCC).
    min_obs_ct : int, default 8
        Catalog observations that link a pair into a cluster (OBSCT); with both kinds
        their sum is used, and 0 turns clustering off.
    min_pair_station_distance : float, default -9000 (off)
        Drop observations at stations nearer (m) to the pair; not positive is off
        (MINDS).
    max_pair_station_distance : float, default -9000 (off)
        Drop observations at stations farther (m) from the pair; not positive is off
        (MAXDS).
    max_gap : float, default -9 (off)
        Drop pairs whose stations leave a larger azimuthal gap (degrees); not positive
        is off (MAXGAP).
    start : str, default "catalog"
        Start from the "catalog" locations or the cluster "centroid" (ISTART).
    solver : str, optional
        "svd" (location errors; at most 200 events) or "lsqr" (ISOLV); by default SVD up
        to 50 events, else LSQR.
    remove_airquakes : bool, default True
        Remove events relocated above the model top; False resets their depth (IAQ).
    iterations : array_like, optional
        Iteration sets, an (n, 10) array (NSET and the iteration lines; see
        `relocate_arrays()`); by default for the data given.
    lsqr_errors : bool, default False
        Report LSQR location errors (NaN otherwise); they are not comparable with
        hypoDD's.
    inplace : bool, default False
        Add the results to ``catalog`` itself and return it; otherwise ``catalog`` is
        not changed (see Notes).

    Returns
    -------
    Catalog or EventTables
        The catalog with the results, of the kind of ``catalog`` (an ObsPy or
        obsplus pydantic Catalog or Event, or
        `aseis.core.tables.EventTables`). Every relocated event gets a
        new preferred origin (method ``smi:local/aseis/method/hypodd``) whose
        comment gives its cluster and the data used, with the errors as origin
        uncertainty, depth and time errors (95% confidence level) when the solver
        gives them (SVD, or LSQR with ``lsqr_errors``). Events that HypoDD did
        not relocate keep their origins and get a comment saying why; events
        skipped for an incomplete origin are unchanged. `relocate_tables()`
        gives the results as one table, and `relocate_arrays()` the raw
        arrays.

    Raises
    ------
    TypeError
        A keyword that the function does not take, or a ``velocity_model`` that is not
        an `xarray.Dataset`.
    ValueError
        Invalid parameters or tables (checked before the catalog is read), such as a
        negative ``max_distance`` when ph2dt runs, or ``solver="svd"`` with more than
        ``LIMITS["max_svd_events"]`` events; a 3D ``velocity_model`` (HypoDD supports
        1D models only; `aseis.growclust.relocate()` takes travel-time grids
        of 3D ones).

    Warns
    -----
    EventSkippedWarning
        Events without a complete origin, skipped (named in one warning).
    MissingStationWarning
        Picks and differential times at stations without coordinates, dropped.
    DataDroppedWarning
        Differential times of unknown events, dropped, and those of ``catalog_dt`` and
        ``cross_dt`` with a negative weight (hypoDD uses no weight below 1e-5, as the
        original does).
    NotRelocatedWarning
        Events HypoDD does not relocate (named in one warning).
    PickWeightChangeWarning
        Once per session, when pick weights differ from the rule before (also a
        ``FutureWarning``).
    HypoddWarning
        A type weight of -9 in ``iterations`` for data that are given: hypoDD reads it
        as -999, a weight of 999, not "data not used" (see `relocate_arrays()`).
        Also ph2dt keywords given with ``catalog_dt`` or ``use_catalog=False``, which do
        not use them.

    Notes
    -----
    Parameters left ``None`` take the value of `DEFAULTS`. They are checked before
    the catalog is read.

    ``catalog`` is anything `aseis.core.tables.to_tables()` reads: an ObsPy or
    obsplus pydantic Catalog or Event, or event tables
    (`aseis.core.tables.EventTables`, or a mapping of table names to DataFrames,
    e.g. ``{"events": events, "origins": origins, "picks": picks}``;
    `aseis.hypodd.io.read_inputs()` gives one from HypoDD's files). The reference
    origins (preferred, else last) are the starting locations, and the P and S picks
    (`aseis.core.select.phase_picks()`) give the catalog differential times.

    ``stations`` is an Inventory (station or channel level), a DataFrame with network,
    station, latitude, longitude and elevation (m), or a
    `aseis.core.stations.channel_table()`. Each station takes the coordinates of its
    first channel. Events relocated above the top of ``velocity_model`` are air quakes,
    and stations below it are put on it.

    ``catalog_dt`` is the table of `catalog_differential_times()` or
    `aseis.core.relative.catalog_differential_times()` (event_id_1, event_id_2,
    network, station, phase, dt, weight). ``dt`` and ``weight`` are used; optional
    travel_time_1 and travel_time_2 columns must agree with dt; a ``kind`` column, where
    given, must be "ct". Rows with a weight below 1e-5 are not used, negative ones with
    a warning (the tables of aseis have none). In ``cross_dt`` dt is the travel time at
    event 1 minus at event 2, the ``weight`` column is the data weight (it may be the
    correlation coefficient), ``cc`` is not used and ``kind``, where given, must be
    "cc".

    The ph2dt parameters (``min_weight``, ``max_separation``, ``max_neighbors``,
    ``min_links``, ``min_observations``, ``max_observations``, and ``max_distance`` as
    MAXDIST) apply when the catalog differential times are made here, as in
    `catalog_differential_times()`; with ``catalog_dt`` or ``use_catalog=False``
    they are not used, with a warning. A negative ``max_distance`` is a ValueError when
    ph2dt runs (it would keep no station); otherwise it is no limit for hypoDD, as the
    original reads DIST, and 0 keeps no station. The defaults, 500000 m and 150000 m,
    are the user guide's; `aseis.reference.hypodd` uses the same.

    ``solver=None`` takes SVD when there are at most ``DEFAULTS["auto_svd_events"]``
    (50) events, where it takes a few seconds and gives location errors, else LSQR. SVD
    time grows with the cube of the number of events; more than
    ``LIMITS["max_svd_events"]`` events with ``solver="svd"`` are a ValueError.

    All warnings subclass `HypoddWarning`; the skipped, missing-station and
    not-relocated kinds also the shared kinds of `aseis.core.warnings`. Objects
    that `aseis.core.tables.to_tables()` leaves out (repeated resource ids within an
    event, times out of range) are reported with its shared warnings, which are not
    `HypoddWarning`. The location errors are 1.96 sigma (95% confidence) relative
    errors within the cluster.

    With ``inplace=False`` results share unchanged objects with the input; deepcopy to
    edit them: an object result has a shallow copy of every event,
    with its own lists, holding the same picks, origins and other objects as
    ``catalog``.

    Examples
    --------
    ```python
    import aseis.hypodd as hdd
    import aseis.hypoinverse as hypo
    from aseis import examples

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    relocated = hdd.relocate(located, ex.inventory, ex.model)
    print(relocated[0].preferred_origin().comments[0].text)  # HypoDD cluster 1; ...
    ```

    More in the [HypoDD guide](../user-guide/hypodd.qmd).
    """
    kind = T.check_input(catalog, inplace=inplace)
    options = {k: v for k, v in locals().items() if k in _KEYWORDS}
    # A tables result carries the tables' picks; an object result keeps the
    # source's.
    inputs, frame = _run(catalog, stations, velocity_model, options, kind == "tables")
    return T.output_results(catalog, inputs.tables, results(frame), inplace=inplace)
