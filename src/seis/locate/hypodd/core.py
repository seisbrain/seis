"""Double-difference relocation with the HypoDD rewrite."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.array_utils import byte_bounds

from seis._seis import hypodd as _hypodd
from seis.citations import cite
from seis.core import _warn
from seis.core import tables as T
from seis.core._params import Defaults, reject_unknown
from seis.core.select import phase_codes
from seis.core.stations import StationsLike
from seis.core.velocity import check_layered_model, require_1d
from seis.locate._relocated import read_arrivals
from seis.locate.hypodd._catalog import (
    SKIPPED,
    THREE_D_ALTERNATIVE,
    Inputs,
    catalog_picks,
    checked_differential_times,
    collect,
    data_kinds,
    differential_time_columns,
    dt_frame,
    events_input,
    model_columns,
    model_path,
    results,
)
from seis.warnings import LocationFailedWarning, QualityWarning

DEFAULTS = Defaults(
    {
        **_hypodd.DEFAULTS,
        # Catalog API: solver=None takes SVD up to this many events, else
        # LSQR. SVD time grows with the cube of the number of events: on one
        # core, with the default 12 iterations, a synthetic catalog took 2.4
        # s at 50 events, 10 s at 100 and 88 s at 200, against 0.2 to 0.7 s
        # for LSQR (see the crate's PORTING.md).
        "auto_svd_events": 50,
    }
)
"""
Defaults of the parameters left ``None``, from the Rust crate: ph2dt's
under ``"ph2dt"``, hypoDD's at the top level, with the default iteration
sets for cross-correlation, catalog and both kinds of data as
``iterations_cc``, ``iterations_ct`` and ``iterations_both`` ((n, 10)
arrays). ``solver`` ("lsqr") is the default of `relocate_arrays()` only:
`relocate()` and `relocate_tables()` choose by the number of events (SVD
up to ``auto_svd_events``, else LSQR) when ``solver`` is None.
"""

LIMITS = MappingProxyType(dict(_hypodd.LIMITS))
"""
Largest inputs of a call (more are a ValueError, checked before anything
is allocated): rows of events, stations, picks, and differential times
of each kind (also the rows ph2dt keeps); ``max_broadcast_rays``, the
most rays of a `travel_times()` call unless an input holds a value for
every ray (broadcast inputs describe many rays in little memory);
``max_svd_events``, the largest cluster the SVD solver takes.
"""

STATUS = {SKIPPED: "skipped: incomplete origin", **_hypodd.EVENT_STATUS}
"""
Meaning of the ``status`` codes of `relocate_arrays()` (0: relocated),
and of -1 in the tables of `relocate_tables()`.
"""

PH2DT_STATUS = dict(_hypodd.PH2DT_STATUS)
"""
Meaning of the ``status`` codes of `ph2dt_differential_times_arrays()`
(0: linked).
"""

CLUSTER_STATUS = dict(_hypodd.CLUSTER_STATUS)
"""
Meaning of the ``status`` codes of the ``clusters`` table of
`relocate_arrays()` (0: relocated, at least one of its events; 1: not selected
by ``cluster``; 2: failed, with the reason in its ``message``: a numerical
failure, or none of its events was relocated).
"""

#: Factor from HypoDD's east and north errors, 1.96 standard deviations each,
#: to the semi-axes of the horizontal ellipse that holds 95% of a bivariate
#: normal with uncorrelated east and north errors (HypoDD gives no covariance):
#: sqrt(-2 ln 0.05) = 2.4477 standard deviations. Per-axis 1.96 sigma would
#: hold 1 - exp(-1.96**2 / 2) = 85.4%.
_ELLIPSE_95 = math.sqrt(-2.0 * math.log(0.05)) / 1.96

#: The event status of the events of a cluster that failed numerically
#: (`STATUS`); only these take the cluster's message as their reason.
_CLUSTER_FAILED = 9

#: Columns of the iteration sets holding the type weights of
#: cross-correlation (WTCCP, WTCCS) and catalog (WTCTP, WTCTS) data.
_TYPE_WEIGHT_COLUMNS = {"cc": (1, 2), "ct": (5, 6)}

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
"""Columns of the per-event results of `relocate_arrays()`."""


def ph2dt_differential_times_arrays(
    events: dict,
    stations: dict,
    picks: dict,
    *,
    min_weight: float | None = None,
    max_pair_station_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    r"""
    Catalog differential times from absolute picks (ph2dt), on arrays.

    Parameters
    ----------
    events : dict
        ``id`` (int64), ``time`` (s since 1970-01-01 UTC), ``latitude``,
        ``longitude`` and ``depth`` (m below sea level).
    stations : dict
        ``latitude``, ``longitude`` and ``elevation`` (m above sea level).
    picks : dict
        ``event`` and ``station`` (rows of those tables, int64), ``time`` (travel time,
        s), ``weight`` and ``phase`` (0 for P, 1 for S).
    min_weight : float, default 0
        Picks with a smaller (non-negative) weight are not used (MINWGHT). At 0,
        picks of weight 0 are used, such as those a locator rejected; 1e-5 leaves
        them out (see Notes).
    max_pair_station_distance : float, default 500000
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
        separations in m). The selection depends on differences of depths
        only, so any common datum selects the same, up to ph2dt's single
        precision (depths are rounded to float32 first, which can move a
        separation that equals ``max_separation`` to within that rounding
        across it); only the
        offsets of ``stats`` change.

    Notes
    -----
    Parameters left ``None`` take the value of ``DEFAULTS["ph2dt"]``. The tables are
    dicts of one-dimensional arrays; float64 and int64 arrays are used without copying.

    Each event scans its neighbors within ``max_separation`` m, nearest first, until
    ``max_neighbors`` of them are strong (at least ``max(min_links, min_observations,
    1)`` observations; weaker pairs are kept but not counted). Each pair gets the P and
    S travel time differences at common stations within
    ``max_pair_station_distance`` m of the pair:
    those with a pick flagged by a negative weight always, the others from the station
    nearest the pair up to ``max_observations``. Pairs with fewer than
    ``min_observations`` are dropped. As in the original, both counts are of the
    observations a pair could take before the ``max_observations`` cap, so with
    ``min_observations`` above ``max_observations`` pairs keep fewer than
    ``min_observations``. Picks with weights below ``min_weight`` (but not negative) are
    not used; at the default 0, picks of weight 0 are used, as by the original. A pair
    of them weighs 0, which `relocate()` does not use, but one beside a pick of weight 1
    gives a differential time of weight 0.5, which it uses. Hypoinverse and NonLinLoc
    give weight 0 to the picks they reject: a positive ``min_weight``, such as 1e-5,
    leaves those out.

    Following the user guide, delay times larger than the inter-event travel time at
    4000 m/s (P) or 2300 m/s (S) plus 0.5 s are removed as outliers:

    $$
    \left\lvert (t_k^i - t_0^i) - (t_k^j - t_0^j) \right\rvert
    > \frac{s_{ij}}{v} + 0.5\ \mathrm{s},
    $$

    where $t_k^i - t_0^i$ and $t_k^j - t_0^j$ are the observed travel times (s) of the
    two events at the same station and phase (pick time less catalog origin time),
    $s_{ij}$ the hypocentral separation of the pair (m) and $v$ 4000 m/s (P) or
    2300 m/s (S). A kept observation's ``weight`` is
    $(\lvert w^i \rvert + \lvert w^j \rvert) / 2$, the mean magnitude of the two
    pick weights. At most `LIMITS`
    ``["max_diff_times"]`` differential times and outliers are kept (a ValueError
    beyond).
    """
    return _hypodd.ph2dt(
        events,
        stations,
        picks,
        min_weight=min_weight,
        max_pair_station_distance=max_pair_station_distance,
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


@cite("paige1982")
def relocate_arrays(
    events: dict,
    stations: dict,
    velocity_model: pd.DataFrame | str | os.PathLike,
    *,
    catalog_dt: dict | None = None,
    cross_dt: dict | None = None,
    phases: str | None = None,
    max_centroid_distance: float | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    min_pair_station_distance: float | None = None,
    max_pair_station_distance: float | None = None,
    max_azimuthal_gap: float | None = None,
    start: str | None = None,
    solver: str | None = None,
    remove_airquakes: bool | None = None,
    iterations=None,
    cluster: int | None = None,
    event_ids=None,
    lsqr_errors: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    r"""
    Relocate events with HypoDD's double-difference method, on arrays.

    Parameters
    ----------
    events : dict
        ``id`` (int64), ``time`` (s since 1970-01-01 UTC), ``latitude``,
        ``longitude``, ``depth`` (m below sea level), and optionally
        ``magnitude``, ``horizontal_error``, ``depth_error`` (m) and ``rms``
        (s).
    stations : dict
        ``latitude``, ``longitude`` and ``elevation`` (m above sea level, which a
        station with data needs; stations
        below the top of ``velocity_model`` are put on it).
    velocity_model : pandas.DataFrame, str or PathLike
        1D model (`seis.core.velocity.layered_model()`, layer tops in m below sea
        level), or the path of a 1D model file (`seis.io.as_velocity_model()`); its
        top is HypoDD's surface (see Notes).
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
    max_centroid_distance : float, default 150000
        Largest station distance (m) from the events' centroid (DIST); ``inf`` is no
        limit, and so is a negative one; 0 keeps no station.
    min_obs_cc : int, default 0
        Cross-correlation observations that link a pair into a cluster (OBSCC).
    min_obs_ct : int, default 8
        Catalog observations that link a pair into a cluster (OBSCT); with both kinds
        their sum is used, and 0 turns clustering off.
    min_pair_station_distance : float, default 0
        Drop observations at stations nearer (m) to the pair (MINDS).
    max_pair_station_distance : float, default inf
        Drop observations at stations farther (m) from the pair (MAXDS); ``inf`` is no
        limit, and so is one that is not positive.
    max_azimuthal_gap : float, default inf
        Drop pairs whose stations leave a larger azimuthal gap (degrees) (MAXGAP);
        ``inf`` is no limit, and so is one that is not positive.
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
        ``depth`` (m below sea level) and ``time`` (s since 1970-01-01
        UTC); offsets ``x``, ``y``, ``z`` (m east, north and down from the
        cluster centroid) and their initial values; errors ``x_error``,
        ``y_error``, ``z_error`` (m) and ``time_error`` (s), each 1.96
        standard deviations (the half-width of a 95 % interval); the numbers
        of differential times used and their RMS residuals (s); NaN for
        events not relocated), ``clusters`` (one row per cluster, largest
        first: ``number`` (1-based), ``n_events``, ``status`` (see
        `CLUSTER_STATUS`), the ``latitude``, ``longitude`` and ``depth`` (m) of
        its centroid (NaN unless relocated), and ``message``, why it failed (empty
        otherwise)), ``stations`` (residuals per station),
        ``residuals`` (per differential time of the last iteration, with ``input_row``
        the row of its input table and ``kind`` 1 to 4 for cc P, cc S, ct P and ct S),
        ``iterations`` (the iteration log) and ``selection``, counts of the data
        selection: ``stations_used`` (stations within ``max_centroid_distance`` of the
        centroid), ``ct_read``, ``cc_read`` (rows given), ``ct_kept``, ``cc_kept``
        (observations used), and the observations dropped: ``station_distance``
        (only for a station beyond ``max_centroid_distance``), ``bad_station`` (a
        station without valid coordinates), ``cc_unknown_otc`` (an unknown origin time
        correction), ``pair_station_distance`` (MINDS, MAXDS) and ``gap`` (MAXGAP).

    Notes
    -----
    Parameters left ``None`` take the value of `DEFAULTS`. Give ``catalog_dt``,
    ``cross_dt`` or both. The tables are dicts of one-dimensional arrays; float64 and
    int64 arrays are used without copying, except ``depth`` and ``elevation`` when
    the model's top is not at sea level.

    Depths and elevations are relative to sea level, as everywhere in seis. hypoDD
    reads them in a frame whose surface is the top of the model: they are converted
    to it (depth minus the top, elevation plus the top) and the results back.

    The ``origin_time_correction`` of ``cross_dt`` is subtracted from ``dt``; NaN is
    unknown (-999 in dt.cc), and such rows are dropped, as hypoDD drops them.

    In ``iterations`` a cutoff (WRCC, WDCC, WRCT, WDCT) of ``inf`` is none, and so is
    one that is not positive, as -9 in the user guide. A type
    weight (WTCCP, WTCCS, WTCTP, WTCTS) of -9, which the user guide calls "data not
    used", is read as -999, as the original program reads it: a weight of 999
    (negative weights are used with their magnitude). Use 0 to leave a type of data
    out of a set. A set with a residual or distance cutoff removes data of either
    weight for the rest of the run, and so does an iteration repeated without its air
    quakes.
    `relocate()` and `relocate_tables()` warn of a -9 type weight for data that
    are given. Warnings and errors name a set by its row counted from 1 ("iteration set
    2" is the second row); no result holds a set number.

    The LSQR error estimates of ``lsqr_errors`` are not comparable with hypoDD's (see
    the crate's PORTING.md).

    In ``residuals``, the ``residual`` of a differential time of events $i$ and $j$
    at the receiver of pick $k$ is its double difference at the final locations (s):

    $$
    dr_k^{ij} = \mathrm{dt}_k^{ij} - \left(T_k(\mathbf{x}^i) + \delta t_0^i
    - T_k(\mathbf{x}^j) - \delta t_0^j\right),
    $$

    where $\mathrm{dt}_k^{ij}$ is the table's ``dt`` (``travel_time_1``
    minus ``travel_time_2`` of ``catalog_dt``, or ``dt`` of ``cross_dt`` less its
    ``origin_time_correction``),
    $T_k(\mathbf{x})$ the travel time (s) from the relocated hypocentre $\mathbf{x}$
    and $\delta t_0$ the change of origin time (s). Its ``weight`` is that of the last
    iteration: the input weight times the iteration set's type weight (with its sign;
    -9 is read as -999, and the solution uses the magnitude) times, once an iteration
    of the cluster has succeeded and with a distance cutoff WD (WDCC or WDCT), the
    distance weight $\max\left(0, 1 - (s / \mathrm{WD})^a\right)^a$ ($a$ 5 for
    cross-correlation data, 3 for catalog data; $s$ the separation where the
    iteration started, not the final ``separation``) times, in a set with a residual
    cutoff, the misfit weight
    $\max\left(0, 1 - (\lvert dr \rvert / c)^3\right)^3$, where $c$ is WRCC or WRCT
    (s) below 1 and otherwise that factor times the median absolute deviation of the
    class's residuals divided by 0.67449 (with $c = 0$, only an exact fit keeps its
    weight). In a set with any cutoff, and in an iteration repeated without its air
    quakes, data whose weight falls below 1e-5 are dropped for the rest of the run
    ([About HypoDD](../about/hypodd.qmd#method)).

    ``message`` is a pyarrow string array, as text is in every seis array result:
    ``pd.array(m, dtype="str")`` gives pandas strings, ``m.to_pylist()`` a list and
    ``m[i].as_py()`` one ``str``; a pyarrow scalar never equals a ``str``.
    """
    velocity_model = model_path(velocity_model)
    top, vp, vs = model_columns(velocity_model)
    datum = float(velocity_model["depth"].values[0])
    events = _to_datum(events, "depth", -datum, LIMITS["max_events"])
    stations = _to_datum(stations, "elevation", datum, LIMITS["max_stations"])
    result = _hypodd.relocate(
        events,
        stations,
        top,
        vp,
        vs,
        catalog_dt=catalog_dt,
        cross_dt=cross_dt,
        phases=phases,
        max_centroid_distance=max_centroid_distance,
        min_obs_cc=min_obs_cc,
        min_obs_ct=min_obs_ct,
        min_pair_station_distance=min_pair_station_distance,
        max_pair_station_distance=max_pair_station_distance,
        max_azimuthal_gap=max_azimuthal_gap,
        start=start,
        solver=solver,
        remove_airquakes=remove_airquakes,
        iterations=_iterations(iterations),
        cluster=cluster,
        event_ids=None if event_ids is None else np.asarray(event_ids, dtype=np.int64),
        lsqr_errors=lsqr_errors,
        _debug_input_addresses=_debug_input_addresses,
    )
    if datum:
        for table in ("events", "clusters"):
            depth = result[table]["depth"]
            depth += datum  # (in place: the arrays stay Rust's, not copied)
    return result


def _to_datum(table: dict, name: str, shift: float, limit: int) -> dict:
    """``table`` with its column ``name`` shifted by ``shift`` (a new
    array), as given when there is no shift, no such column, or more than
    ``limit`` values (which the binding refuses before it allocates)."""
    if not shift or not isinstance(table, dict) or name not in table:
        return table
    values = np.asarray(table[name])
    if values.ndim != 1 or len(values) > limit:
        return table
    return {**table, name: values.astype(np.float64) + shift}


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
    velocity_model: pd.DataFrame | str | os.PathLike,
    phase,
    source_x,
    source_y,
    source_depth,
    receiver_x,
    receiver_y,
    receiver_depth,
    **kwargs,
) -> dict[str, np.ndarray]:
    """
    First-arrival rays through a layered model, as HypoDD traces them.

    Parameters
    ----------
    velocity_model : pandas.DataFrame, str or PathLike
        1D model (`seis.core.velocity.layered_model()`), layer tops in m below
        sea level, or the path of a 1D model file (`seis.io.as_velocity_model()`).
    phase : str or array_like
        "P" or "S", or an array of them (or of the codes 0 and 1).
    source_x : array_like
        East offsets of the sources (m).
    source_y : array_like
        North offsets of the sources (m).
    source_depth : array_like
        Depths of the sources (m below sea level).
    receiver_x : array_like
        East offsets of the receivers (m).
    receiver_y : array_like
        North offsets of the receivers (m).
    receiver_depth : array_like
        Depths of the receivers (m below sea level; at elevation e m, -e).
    **kwargs
        Unknown keywords raise ``TypeError``.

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
    # (Python names source_depth where source_z was given in its place.)
    reject_unknown("travel_times", kwargs)
    velocity_model = model_path(velocity_model)
    require_1d(velocity_model, "HypoDD", THREE_D_ALTERNATIVE)
    model = check_layered_model(velocity_model)
    # As given (no dtype conversion, so no copy of an array): the check
    # comes first.
    given = (source_x, source_y, source_depth, receiver_x, receiver_y, receiver_depth)
    *coords, ph = (np.asarray(v) for v in (*given, phase))
    shape = _ray_shape([*coords, ph])
    coords = [c.astype(np.float64, copy=False) for c in coords]
    if ph.dtype.kind in "UST" or ph.dtype == object:
        ph = phase_codes(ph.ravel()).reshape(ph.shape)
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


def ph2dt_differential_times(
    catalog,
    stations: StationsLike,
    *,
    min_weight: float | None = None,
    max_pair_station_distance: float | None = None,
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
    min_weight : float, default 0
        Picks with a smaller (non-negative) weight are not used (MINWGHT). At 0,
        picks of weight 0 are used, such as those a locator rejected; 1e-5 leaves
        them out (see Notes).
    max_pair_station_distance : float, default 500000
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
        The differential time table of the
        [io guide](../user-guide/io.qmd#differential-times), as
        `seis.locate.catalog_differential_times()` makes it from the pairs
        that ph2dt selects: ``event_id_1``, ``event_id_2`` (the event ids of
        `seis.core.tables.to_tables()`), ``network``, ``station``,
        ``location``, ``channel``, ``phase``, ``dt`` (travel time at event 1
        minus at event 2, s), ``weight`` (ph2dt's (|w1| + |w2|) / 2 of the
        two picks; never negative), ``cc`` (NaN: no correlation), ``kind``
        ("ct"), ``pick_id_1``, ``pick_id_2``, ``travel_time_1`` and
        ``travel_time_2`` (s). `ph2dt_differential_times_arrays()` gives the
        raw arrays.

    Warns
    -----
    EventSkippedWarning
        Events without a complete origin, skipped.
    PickSkippedWarning
        Rejected picks, picks without a station code or a time, or of a phase
        seis does not know, dropped; its subclass `DuplicatePickWarning` for
        second P or S picks of an event at a station.
    MissingStationWarning
        Picks at stations without coordinates, dropped.
    StationPositionWarning
        Stations whose picks are on sensors at different positions.

    Notes
    -----
    Parameters left ``None`` take the value of ``DEFAULTS["ph2dt"]``; they are checked
    before the catalog is read. The pairs are chosen as HypoDD's ph2dt chooses them (see
    `ph2dt_differential_times_arrays()`), not by the rule of
    `seis.locate.catalog_differential_times()` (every two events within a
    distance) that the rest of seis shares. The selection depends on
    differences of depths only (up to ph2dt's single-precision rounding of
    depths), so it needs no velocity model.

    ``catalog`` is anything `seis.core.tables.to_tables()` reads (an ObsPy or
    pydantic Catalog or Event, or event tables); ``stations`` an Inventory
    (station or channel level) or a DataFrame with network, station, latitude, longitude
    and elevation (m), or a `seis.core.stations.channel_table()`. A pick's sensor is
    that of its channel and location at its time
    (`seis.core.stations.StationLookup`); HypoDD has one position per station
    code, that of the station's first pick's sensor (a
    `seis.warnings.StationPositionWarning` where other picks' are elsewhere).
    Picks that fit several positions of their station (without channel codes, or at
    a time no epoch holds) are used at its first listed channel with coordinates.
    The P and S picks (`seis.core.select.phase_picks()`; the first per event,
    station and phase) of events with a complete reference origin (preferred, else
    last) at known stations are paired.

    A pick's a-priori weight w is the ``time_weight`` of its arrival at the reference
    origin where that is finite, else 1 (the rule of `seis.core._relative`). As in
    ph2dt (OFR 01-113), a negative weight flags a pick to use always, with the weight
    |w|. Hypoinverse and NonLinLoc give weight 0 to the picks they reject. At the
    default ``min_weight`` such a pick beside one of weight 1 gives a differential time
    of weight 0.5, which `relocate()` uses, and GrowClust, which reads no ``weight``,
    uses it in full: give ``min_weight=1e-5`` to leave those picks out.

    Order and orientation (the rule of seis's own implementation): each event, in
    catalog order, scans its neighbours nearest first, equal separations in
    catalog order, until it has ``max_neighbors`` strong ones. A pair belongs to
    the first event, in catalog order, whose scan reaches it, and that event is
    ``event_id_1``, so ``event_id_1`` may come after ``event_id_2`` in the
    catalog. Rows come by ``event_id_1`` in catalog order, then its pairs in scan
    order, then each pair's observations: flagged picks first, then stations
    nearest the pair's midpoint (equal distances in station order, S before P at
    one station). Swapping ``event_id_1`` and ``event_id_2`` of a row negates
    ``dt`` and swaps ``pick_id_1`` with ``pick_id_2`` and ``travel_time_1`` with
    ``travel_time_2``; it is the same observation (its double-difference equation
    is negated), so normalize the orientation before comparing two tables.

    Examples
    --------
    Choose the pairs once and reuse them:

    ```python
    import seis.locate.hypodd as hdd
    import seis.locate.hypoinverse as hypo
    from seis import examples

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    dt = hdd.ph2dt_differential_times(located, ex.inventory, max_separation=8000.0)
    relocated = hdd.relocate(located, ex.inventory, ex.model, differential_times=dt)
    print(len(dt), "differential times")  # 1440
    ```

    More in the [HypoDD guide](../user-guide/hypodd.qmd).
    """
    options: dict[str, Any] = {
        "min_weight": min_weight,
        "max_pair_station_distance": max_pair_station_distance,
        "max_separation": max_separation,
        "max_neighbors": max_neighbors,
        "min_links": min_links,
        "min_observations": min_observations,
        "max_observations": max_observations,
    }
    _hypodd.check_ph2dt_params(**options)
    inputs = collect(catalog, stations)
    cols, picks = catalog_picks(inputs)
    out = ph2dt_differential_times_arrays(
        inputs.events, inputs.stations, cols, **options
    )
    return dt_frame(out["dt"], picks, cols["time"])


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
    "cluster_size",
    "n_dt_p",
    "n_dt_s",
    "n_cc_p",
    "n_cc_s",
    "n_ct_p",
    "n_ct_s",
    "rms_cc",
    "rms_ct",
)
"""
Columns of `relocate_tables()` (the names of the origins table of
`seis.core.tables` where they exist; depths and spatial uncertainties in
m; the uncertainties are 95% half-widths, see `relocate_tables()`).
"""

#: The hypoDD keywords of `relocate_tables()` and `relocate()`,
#: which `relocate_arrays()` takes too.
_HYPODD_KEYWORDS = (
    "phases",
    "max_centroid_distance",
    "min_obs_cc",
    "min_obs_ct",
    "min_pair_station_distance",
    "max_pair_station_distance",
    "max_azimuthal_gap",
    "start",
    "solver",
    "remove_airquakes",
    "iterations",
    "lsqr_errors",
)

#: Keywords of `relocate_tables()` and `relocate()`: the data and the
#: hypoDD keywords.
_KEYWORDS = ("differential_times", *_HYPODD_KEYWORDS)


def _check(opt: dict, velocity_model) -> pd.DataFrame:
    """
    Raise TypeError or ValueError for invalid parameters (the bindings'
    ``check_params`` with the model, and the check of the table given),
    before the catalog is read. Returns the checked table
    (`checked_differential_times()`).
    """
    if not isinstance(opt["differential_times"], pd.DataFrame):
        raise TypeError(
            "differential_times must be a DataFrame: catalog differential times "
            "(seis.locate.hypodd.ph2dt_differential_times), cross-correlation ones "
            "(seis.waveform.correlation_differential_times) or both in one table"
        )
    model = model_columns(velocity_model)
    table = checked_differential_times(opt["differential_times"])
    if opt["solver"] is not None and opt["solver"] not in ("svd", "lsqr"):
        raise ValueError(f"solver must be 'svd' or 'lsqr', not {opt['solver']!r}")
    _hypodd.check_params(
        data="cc",
        model=model,
        iterations=_iterations(opt["iterations"]),
        **{k: opt[k] for k in _HYPODD_KEYWORDS if k != "iterations"},
    )
    _warn_type_weights(opt["iterations"], data_kinds(table))
    return table


def _warn_type_weights(iterations, kinds: list[str]) -> None:
    """A `QualityWarning` for type weights of -9 of the data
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
        _warn.warn(
            QualityWarning,
            f"iteration set(s) {', '.join(str(i + 1) for i in sets)} give a type "
            "weight (WTCCP, WTCCS, WTCTP or WTCTS) of -9, which the user guide "
            "calls 'data not used' but hypoDD reads as -999: those data weigh "
            "999. Give 0 to leave them out of a set. (A set with any cutoff, WRCC, "
            "WDCC, WRCT or WDCT, removes data of either weight for the rest of the "
            "run, and so does an iteration repeated without its air quakes.)",
        )


def _run(
    catalog,
    stations: StationsLike,
    velocity_model,
    options: dict,
    keep_picks: bool = False,
):
    """Collect, relocate and tabulate; see `relocate_tables()`. Returns the
    inputs and the table. The picks are read only when ``keep_picks`` (an
    output with arrivals, built from the tables) and the catalog has
    arrivals to carry (`read_arrivals()`), after the parameters are
    checked."""
    opt: dict[str, Any] = dict.fromkeys(_KEYWORDS) | options
    velocity_model = model_path(velocity_model)
    table = _check(opt, velocity_model)
    read = keep_picks and read_arrivals(catalog)
    inputs = collect(catalog, stations, read_picks=read)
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
    data, dropped = differential_time_columns(table, inputs)
    dropped.warn()
    hypodd_options: dict[str, Any] = {k: opt[k] for k in _HYPODD_KEYWORDS}
    hypodd_options["solver"] = solver
    result = relocate_arrays(
        inputs.events,
        inputs.stations,
        velocity_model,
        catalog_dt=data.get("ct"),
        cross_dt=data.get("cc"),
        **hypodd_options,
    )
    frame = _origin_frame(inputs, result)
    frame.attrs["selection"] = {k: int(v) for k, v in result["selection"].items()}
    return inputs, frame


def _cluster_sizes(cluster: np.ndarray, relocated: np.ndarray) -> np.ndarray:
    """The number of relocated events in each event's cluster (0 without
    one)."""
    sizes = pd.Series(cluster[relocated]).value_counts()
    return pd.Series(cluster).map(sizes).fillna(0).to_numpy(dtype=np.int64)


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
            note = messages.get(c) if s == _CLUSTER_FAILED else None
            reason[r] = STATUS[s] + (f": {note}" if note else "")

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
    depth[rows[moved]] = ev["depth"][moved]
    frame = pd.DataFrame(
        {
            "event_id": pd.array(inputs.all_ids.astype(str), dtype="str"),
            "time": time.view("datetime64[ns]"),
            "latitude": lat,
            "longitude": lon,
            "depth": depth,
            "horizontal_uncertainty": np.maximum(ex, ey) * _ELLIPSE_95,
            "min_horizontal_uncertainty": np.minimum(ex, ey) * _ELLIPSE_95,
            "max_horizontal_uncertainty": np.maximum(ex, ey) * _ELLIPSE_95,
            "azimuth_max_horizontal_uncertainty": np.where(
                np.isfinite(ex) & np.isfinite(ey), np.where(ex >= ey, 90.0, 0.0), np.nan
            ),
            "depth_uncertainty": spread(ev["z_error"]),
            "time_uncertainty": spread(ev["time_error"]),
            "relocated": ok,
            "status": status,
            "reason": pd.array(reason, dtype="str"),
            "cluster": cluster,
            "cluster_size": _cluster_sizes(cluster, ok),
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
    _warn.warn_events(
        LocationFailedWarning,
        "not relocated",
        failed,
    )
    return frame


@cite("paige1982")
def relocate_tables(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike,
    *,
    differential_times: pd.DataFrame,
    phases: str | None = None,
    max_centroid_distance: float | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    min_pair_station_distance: float | None = None,
    max_pair_station_distance: float | None = None,
    max_azimuthal_gap: float | None = None,
    start: str | None = None,
    solver: str | None = None,
    remove_airquakes: bool | None = None,
    iterations: Sequence[Sequence[float]] | None = None,
    lsqr_errors: bool | None = None,
) -> pd.DataFrame:
    r"""
    Relocate events with HypoDD's double-difference method into a table.

    Parameters
    ----------
    catalog : DataFrame, Catalog, Event or EventTables
        The events and their starting locations: an events table with
        ``event_id``, ``time``, ``latitude``, ``longitude`` and ``depth`` (m below
        sea level), as `seis.locate.events_table()` gives it and
        `seis.locate.growclust.relocate_tables()` takes it, or a catalog (see
        Notes).
    stations : Inventory or DataFrame
        Station coordinates (see Notes).
    velocity_model : pandas.DataFrame, str or PathLike
        1D model (`seis.core.velocity.layered_model()`), layer tops in m below
        sea level, or the path of a 1D model file
        (`seis.io.as_velocity_model()`); its top is HypoDD's surface.
    differential_times : DataFrame
        The differential times (`seis.locate.check_differential_times()`): catalog rows
        (``kind`` "ct", dt.ct; `ph2dt_differential_times()`), cross-correlation
        rows (``kind`` "cc", dt.cc; `seis.waveform.correlation_differential_times()`)
        or both (see Notes).
    phases : str, default "PS"
        Phases used: "P", "S" or "PS" (IPHA).
    max_centroid_distance : float, default 150000
        Largest station distance (m) from the events' centroid (DIST); ``inf`` is no
        limit, and so is a negative one; 0 keeps no station.
    min_obs_cc : int, default 0
        Cross-correlation observations that link a pair into a cluster (OBSCC).
    min_obs_ct : int, default 8
        Catalog observations that link a pair into a cluster (OBSCT); with both kinds
        their sum is used, and 0 turns clustering off.
    min_pair_station_distance : float, default 0
        Drop observations at stations nearer (m) to the pair (MINDS).
    max_pair_station_distance : float, default inf
        Drop observations at stations farther (m) from the pair (MAXDS); ``inf`` is no
        limit, and so is one that is not positive.
    max_azimuthal_gap : float, default inf
        Drop pairs whose stations leave a larger azimuthal gap (degrees) (MAXGAP);
        ``inf`` is no limit, and so is one that is not positive.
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
        (`ORIGIN_COLUMNS`): ``event_id`` (as `seis.core.tables.to_tables()`
        gives it); the ``time``, ``latitude``, ``longitude`` and ``depth`` (m below sea
        level), relocated where ``relocated`` is True and the reference origin's
        otherwise (missing without one); the location errors when the solver gives them
        (SVD, or LSQR with ``lsqr_errors``), each 1.96 standard deviations, the
        half-width of a 95% confidence interval (HypoDD's EX, EY, EZ: the diagonal of
        the solution covariance times the variance of the weighted residuals, 1.96 found
        by black-box comparison; with LSQR its standard errors times 1.96, which the
        user guide calls not meaningful), relative to the other events of the cluster,
        not absolute: ``horizontal_uncertainty`` (m) with the min, max and azimuth of
        the max, the semi-axes of an ellipse along east and north that holds 95% in
        two dimensions if the east and north errors are uncorrelated (HypoDD gives no
        covariance): the east and north errors times 2.4477/1.96, 2.4477 sigma, NaN
        unless both are known; ``depth_uncertainty`` (m) and
        ``time_uncertainty`` (s). The same column of `seis.locate.growclust` holds a
        bootstrap MAD, not a 95% half-width; `relocate()` writes these errors with
        ``confidence_level`` 95. Then ``relocated``, ``status`` (see
        `STATUS`; -1 for events skipped for an incomplete origin) and
        ``reason`` (empty for relocated events); the ``cluster`` (-1 when none) and
        ``cluster_size`` (its number of relocated events, 0 without one); the
        numbers of P and S differential times used, all data (``n_dt_p``, ``n_dt_s``, as
        in `seis.locate.growclust`) and by kind (``n_cc_p``, ``n_cc_s``
        cross-correlation, ``n_ct_p``, ``n_ct_s`` catalog); and their rms residuals by
        kind (s; ``rms_cc``, ``rms_ct``). ``attrs["selection"]`` holds the counts
        of the data selection (the ``selection`` of `relocate_arrays()`, as ints:
        rows read, observations kept, and those dropped by ``max_centroid_distance`` and
        the other limits). `relocate_arrays()` gives the raw arrays.

    Raises
    ------
    TypeError
        A keyword that the function does not take (the pair selection keywords of
        `ph2dt_differential_times()` among them), ``differential_times`` that is not
        a DataFrame, or a ``velocity_model`` that is neither a table nor a path.
    ValueError
        Invalid parameters or tables (checked before the catalog is read), such as
        ``solver="svd"`` with more than ``LIMITS["max_svd_events"]`` events; a 3D
        ``velocity_model`` (HypoDD supports 1D models only;
        `seis.locate.growclust.relocate()` takes travel-time grids of 3D ones).

    Warns
    -----
    EventSkippedWarning
        Events without a complete origin, skipped (named in one warning).
    MissingStationWarning
        Differential times at stations without coordinates, dropped.
    MissingElevationWarning
        Stations without an elevation, taken at sea level.
    StationPositionWarning
        Stations whose differential times are of sensors at different positions.
    DifferentialTimeSkippedWarning
        Differential times of unknown events, dropped, and those with a negative
        weight or one above 0 but below 1e-5 (hypoDD uses no weight below 1e-5).
    LocationFailedWarning
        Events HypoDD does not relocate (named in one warning).
    QualityWarning
        A type weight of -9 in ``iterations`` for data that are given: hypoDD reads it
        as -999, a weight of 999, not "data not used" (see `relocate_arrays()`).

    Notes
    -----
    Parameters left ``None`` take the value of `DEFAULTS`. They are checked before
    the catalog is read.

    ``catalog`` is anything `seis.core.tables.to_tables()` reads: an ObsPy or
    pydantic Catalog or Event, or event tables
    (`seis.core.tables.EventTables`, or a mapping of table names to DataFrames,
    e.g. ``{"events": events, "origins": origins, "picks": picks}``;
    `seis.locate.hypodd.io.read_inputs()` gives one from HypoDD's files). The reference
    origins (preferred, else last) are the starting locations; the picks are not
    read.

    ``stations`` is an Inventory (station or channel level), a DataFrame with network,
    station, latitude, longitude and elevation (m), or a
    `seis.core.stations.channel_table()`. Each station takes the position of the
    sensor of its first differential time (its elevation less its burial depth): the
    row's channel and location (`seis.core.stations.StationLookup`) at the origin time
    of its first event. Rows that fit several positions of their station (files have no
    channel codes) are used at its first listed channel with coordinates. Events
    relocated above the top of ``velocity_model`` are air quakes, and stations below it
    are put on it.

    ``differential_times`` is the differential time table of the
    [io guide](../user-guide/io.qmd#differential-times):
    `ph2dt_differential_times()` selects catalog pairs as HypoDD's ph2dt does,
    `seis.locate.catalog_differential_times()` takes every pair within a
    distance, and `seis.waveform.correlation_differential_times()` measures pairs by
    cross-correlation; ``pd.concat`` joins them. ``kind`` tells the rows apart: "ct"
    rows are hypoDD's catalog data (dt.ct), "cc" rows its cross-correlation data
    (dt.cc); where it is missing it is inferred from ``cc`` (finite: "cc").
    The kinds present choose the data hypoDD uses (IDAT) and the default
    ``iterations``; an empty table is catalog data. ``dt`` is the travel time at
    event 1 minus at event 2, less ``origin_time_correction`` where given (DT - OTC,
    as hypoDD applies dt.cc's OTC), and ``weight`` the data weight (it may be the
    correlation coefficient); ``cc`` is not used. Catalog rows with both optional
    travel_time_1 and travel_time_2 must agree with dt. Rows with a weight below 1e-5
    are not used, with a warning unless the weight is 0 (the tables of seis have
    no negative weights). A
    station and phase may have a catalog and a cross-correlation row for the same pair:
    hypoDD uses both, each with its own weight.

    ``max_centroid_distance`` is hypoDD's DIST; ph2dt's MAXDIST is the
    ``max_pair_station_distance`` of `ph2dt_differential_times()`. The defaults,
    150000 m and 500000 m, are the user
    guide's.

    ``solver=None`` takes SVD when there are at most ``DEFAULTS["auto_svd_events"]``
    (50) events, where it takes a few seconds and gives location errors, else LSQR. SVD
    time grows with the cube of the number of events; more than
    ``LIMITS["max_svd_events"]`` events with ``solver="svd"`` are a ValueError.

    Objects that `seis.core.tables.to_tables()` leaves out (repeated resource ids
    within an event, times out of range) are named by its own warnings. The
    location errors are 1.96 sigma (95%
    confidence) relative errors within the cluster. With SVD the error of
    parameter $n$ (m, or s for the origin time) is

    $$
    e_n = 1.96\,\sqrt{C_{nn}\,\mathrm{var}}, \qquad
    \mathrm{var} = \frac{1}{\max(M - 4N,\ 1)}
    \sum_{l=1}^{M} \left(r_l - \bar{r}\right)^2,
    $$

    where $C_{nn}$ is the diagonal element of the solution covariance
    $\mathbf{S}\mathbf{V}\mathbf{K}^{-2}\mathbf{V}^{\mathsf{T}}\mathbf{S}$ of the last
    iteration ($\mathbf{V}$, $\mathbf{K}$: the SVD of the column-scaled weighted system
    with its four mean-shift rows; $\mathbf{S}$: the column scales), and $r_l$ the
    weighted residuals (s) of its $M$ differential times (rows of ``residuals``, those
    of weight 0 included) predicted by
    the linearised update, with mean $\bar{r}$, for $N$ events still in the cluster
    (Waldhauser & Ellsworth, 2000, eqs. 12-13;
    [About HypoDD](../about/hypodd.qmd#method)). The horizontal ellipse has
    semi-axes of 2.4477 sigma along east and north, the east and north errors
    times 2.4477/1.96, so that it holds 95% in two dimensions if they are
    uncorrelated (HypoDD gives no covariance).
    """
    options = {k: v for k, v in locals().items() if k in _KEYWORDS}
    return _run(events_input(catalog), stations, velocity_model, options)[1]


@cite("paige1982")
def relocate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike,
    *,
    differential_times: pd.DataFrame,
    phases: str | None = None,
    max_centroid_distance: float | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    min_pair_station_distance: float | None = None,
    max_pair_station_distance: float | None = None,
    max_azimuthal_gap: float | None = None,
    start: str | None = None,
    solver: str | None = None,
    remove_airquakes: bool | None = None,
    iterations: Sequence[Sequence[float]] | None = None,
    lsqr_errors: bool | None = None,
):
    r"""
    Relocate a catalog with HypoDD's double-difference method.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        The events, with their reference origins and picks (see Notes).
    stations : Inventory or DataFrame
        Station coordinates (see Notes).
    velocity_model : pandas.DataFrame, str or PathLike
        1D model (`seis.core.velocity.layered_model()`), layer tops in m below
        sea level, or the path of a 1D model file
        (`seis.io.as_velocity_model()`); its top is HypoDD's surface.
    differential_times : DataFrame
        The differential times (`seis.locate.check_differential_times()`): catalog rows
        (``kind`` "ct", dt.ct; `ph2dt_differential_times()`), cross-correlation
        rows (``kind`` "cc", dt.cc; `seis.waveform.correlation_differential_times()`)
        or both (see Notes).
    phases : str, default "PS"
        Phases used: "P", "S" or "PS" (IPHA).
    max_centroid_distance : float, default 150000
        Largest station distance (m) from the events' centroid (DIST); ``inf`` is no
        limit, and so is a negative one; 0 keeps no station.
    min_obs_cc : int, default 0
        Cross-correlation observations that link a pair into a cluster (OBSCC).
    min_obs_ct : int, default 8
        Catalog observations that link a pair into a cluster (OBSCT); with both kinds
        their sum is used, and 0 turns clustering off.
    min_pair_station_distance : float, default 0
        Drop observations at stations nearer (m) to the pair (MINDS).
    max_pair_station_distance : float, default inf
        Drop observations at stations farther (m) from the pair (MAXDS); ``inf`` is no
        limit, and so is one that is not positive.
    max_azimuthal_gap : float, default inf
        Drop pairs whose stations leave a larger azimuthal gap (degrees) (MAXGAP);
        ``inf`` is no limit, and so is one that is not positive.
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
    Catalog or EventTables
        The catalog with the results, of the kind of ``catalog`` (an ObsPy or
        pydantic Catalog or Event, or
        `seis.core.tables.EventTables`). Every relocated event gets a
        new preferred origin (method ``smi:local/seis/method/hypodd``) whose
        comment gives its cluster and the data used, with the cluster, its
        size and the P and S differential times used as seis's own fields
        (``cluster``, ``cluster_size``, ``n_dt_p``, ``n_dt_s``: origin-table
        columns, see `seis.core.tables.EventTables`), the errors as origin
        uncertainty, depth and time errors (95% confidence level) when the solver
        gives them (SVD, or LSQR with ``lsqr_errors``), and the arrivals of the
        origin it started from: their picks, phases and weights, with the
        distances and azimuths from the new epicentre (no takeoff angles or
        residuals, which belong to the old hypocentre; trace new rays, e.g. with
        `seis.source.hash.focal_mechanisms()`'s ``velocity_models``). Events
        that HypoDD did not relocate keep their origins and get a comment
        saying why; events skipped for an incomplete origin are unchanged.
        `relocate_tables()` gives the results as one table, and
        `relocate_arrays()` the raw arrays.

    Raises
    ------
    TypeError
        A keyword that the function does not take (the pair selection keywords of
        `ph2dt_differential_times()` among them), ``differential_times`` that is not
        a DataFrame, or a ``velocity_model`` that is neither a table nor a path.
    ValueError
        Invalid parameters or tables (checked before the catalog is read), such as
        ``solver="svd"`` with more than ``LIMITS["max_svd_events"]`` events; a 3D
        ``velocity_model`` (HypoDD supports 1D models only;
        `seis.locate.growclust.relocate()` takes travel-time grids of 3D ones).

    Warns
    -----
    EventSkippedWarning
        Events without a complete origin, skipped (named in one warning).
    MissingStationWarning
        Differential times at stations without coordinates, dropped.
    MissingElevationWarning
        Stations without an elevation, taken at sea level.
    StationPositionWarning
        Stations whose differential times are of sensors at different positions.
    DifferentialTimeSkippedWarning
        Differential times of unknown events, dropped, and those with a negative
        weight or one above 0 but below 1e-5 (hypoDD uses no weight below 1e-5).
    LocationFailedWarning
        Events HypoDD does not relocate (named in one warning).
    QualityWarning
        A type weight of -9 in ``iterations`` for data that are given: hypoDD reads it
        as -999, a weight of 999, not "data not used" (see `relocate_arrays()`).

    Notes
    -----
    Parameters left ``None`` take the value of `DEFAULTS`. They are checked before
    the catalog is read.

    ``catalog`` is anything `seis.core.tables.to_tables()` reads: an ObsPy or
    pydantic Catalog or Event, or event tables
    (`seis.core.tables.EventTables`, or a mapping of table names to DataFrames,
    e.g. ``{"events": events, "origins": origins, "picks": picks}``;
    `seis.locate.hypodd.io.read_inputs()` gives one from HypoDD's files). The reference
    origins (preferred, else last) are the starting locations; the picks are not
    read.

    ``stations`` is an Inventory (station or channel level), a DataFrame with network,
    station, latitude, longitude and elevation (m), or a
    `seis.core.stations.channel_table()`. Each station takes the position of the
    sensor of its first differential time (its elevation less its burial depth): the
    row's channel and location (`seis.core.stations.StationLookup`) at the origin time
    of its first event. Rows that fit several positions of their station (files have no
    channel codes) are used at its first listed channel with coordinates. Events
    relocated above the top of ``velocity_model`` are air quakes, and stations below it
    are put on it.

    ``differential_times`` is the differential time table of the
    [io guide](../user-guide/io.qmd#differential-times):
    `ph2dt_differential_times()` selects catalog pairs as HypoDD's ph2dt does,
    `seis.locate.catalog_differential_times()` takes every pair within a
    distance, and `seis.waveform.correlation_differential_times()` measures pairs by
    cross-correlation; ``pd.concat`` joins them. ``kind`` tells the rows apart: "ct"
    rows are hypoDD's catalog data (dt.ct), "cc" rows its cross-correlation data
    (dt.cc); where it is missing it is inferred from ``cc`` (finite: "cc").
    The kinds present choose the data hypoDD uses (IDAT) and the default
    ``iterations``; an empty table is catalog data. ``dt`` is the travel time at
    event 1 minus at event 2, less ``origin_time_correction`` where given (DT - OTC,
    as hypoDD applies dt.cc's OTC), and ``weight`` the data weight (it may be the
    correlation coefficient); ``cc`` is not used. Catalog rows with both optional
    travel_time_1 and travel_time_2 must agree with dt. Rows with a weight below 1e-5
    are not used, with a warning unless the weight is 0 (the tables of seis have
    no negative weights). A
    station and phase may have a catalog and a cross-correlation row for the same pair:
    hypoDD uses both, each with its own weight.

    ``max_centroid_distance`` is hypoDD's DIST; ph2dt's MAXDIST is the
    ``max_pair_station_distance`` of `ph2dt_differential_times()`. The defaults,
    150000 m and 500000 m, are the user
    guide's.

    ``solver=None`` takes SVD when there are at most ``DEFAULTS["auto_svd_events"]``
    (50) events, where it takes a few seconds and gives location errors, else LSQR. SVD
    time grows with the cube of the number of events; more than
    ``LIMITS["max_svd_events"]`` events with ``solver="svd"`` are a ValueError.

    Objects that `seis.core.tables.to_tables()` leaves out (repeated resource ids
    within an event, times out of range) are named by its own warnings. The
    location errors are 1.96 sigma (95%
    confidence) relative errors within the cluster. With SVD the error of
    parameter $n$ (m, or s for the origin time) is

    $$
    e_n = 1.96\,\sqrt{C_{nn}\,\mathrm{var}}, \qquad
    \mathrm{var} = \frac{1}{\max(M - 4N,\ 1)}
    \sum_{l=1}^{M} \left(r_l - \bar{r}\right)^2,
    $$

    where $C_{nn}$ is the diagonal element of the solution covariance
    $\mathbf{S}\mathbf{V}\mathbf{K}^{-2}\mathbf{V}^{\mathsf{T}}\mathbf{S}$ of the last
    iteration ($\mathbf{V}$, $\mathbf{K}$: the SVD of the column-scaled weighted system
    with its four mean-shift rows; $\mathbf{S}$: the column scales), and $r_l$ the
    weighted residuals (s) of its $M$ differential times (rows of ``residuals``, those
    of weight 0 included) predicted by
    the linearised update, with mean $\bar{r}$, for $N$ events still in the cluster
    (Waldhauser & Ellsworth, 2000, eqs. 12-13;
    [About HypoDD](../about/hypodd.qmd#method)). The horizontal ellipse has
    semi-axes of 2.4477 sigma along east and north, the east and north errors
    times 2.4477/1.96, so that it holds 95% in two dimensions if they are
    uncorrelated (HypoDD gives no covariance).

    ``catalog`` is not changed. An ObsPy result is immutable
    (`seis.core.to_catalog()`) and shares unchanged objects (picks, origins,
    ...) with it; `seis.core.to_obspy()` gives an editable copy. A pydantic
    result shares them too: deepcopy it to edit them.

    Examples
    --------
    ```python
    import seis.locate.hypodd as hdd
    import seis.locate.hypoinverse as hypo
    from seis import examples

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    dt = hdd.ph2dt_differential_times(located, ex.inventory)
    relocated = hdd.relocate(located, ex.inventory, ex.model, differential_times=dt)
    origin = relocated.origins.query("preferred").iloc[0]
    print(origin.comments[0])  # HypoDD cluster 1; ...
    ```

    More in the [HypoDD guide](../user-guide/hypodd.qmd).
    """
    T.check_input(catalog)
    options = {k: v for k, v in locals().items() if k in _KEYWORDS}
    # The picks and arrivals are read: the new origins carry the arrivals.
    inputs, frame = _run(catalog, stations, velocity_model, options, True)
    return T.output_results(
        catalog, inputs.tables, results(frame, inputs.tables, stations)
    )
