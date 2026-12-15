"""Focal mechanisms from P polarities (and S/P ratios) with the HASH rewrite."""

from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from aseis._aseis import hash as _hash
from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.checks import as_1d
from aseis.core.params import Defaults
from aseis.core.stations import StationsLike
from aseis.core.velocity import check_layered_model, layer_nodes, require_1d
from aseis.hash._catalog import (
    THREE_D_ALTERNATIVE,
    check_sp_ratios,
    collect,
    mechanism_rows,
    models,
)
from aseis.hash._warnings import (
    DepthClampedWarning,
    EventSkippedWarning,
    MechanismFailedWarning,
)

TakeoffTable = _hash.TakeoffTable
"""
Takeoff angle table of a 1D P velocity model (HASH MK_TABLE).

:func:`takeoff_table` builds one from a velocity model; the class itself
takes the profile as arrays:
``TakeoffTable(depth, velocity, *, min_depth=None, max_depth=None,
depth_step=None, min_distance=None, max_distance=None, distance_step=None,
n_rays=None)``. ``depth`` (km below sea level, non-decreasing; the first is
the surface where the rays arrive; equal depths mark interfaces) and
``velocity`` (km/s) are points of a profile whose velocity varies
exponentially between them. The table covers source depths ``min_depth``
(not above the first ``depth``) to ``max_depth`` (km below sea level) in
``depth_step`` steps and epicentral distances ``min_distance`` to
``max_distance`` (km) in ``distance_step`` steps, tracing ``n_rays`` rays;
``None`` takes the ``table_*`` values of :data:`DEFAULTS`.

The table's ``depths`` and ``distances`` (read-only, not copied) label the
columns and rows of ``angles``, the takeoff angles in degrees from the
downward vertical (QuakeML), NaN where no ray arrives.
``takeoff(distance, depth)`` interpolates them as HASH's GET_TTS and
returns the angles and how each was found (0 none, 1 interpolated,
2 extrapolated). Pass tables to :func:`focal_mechanisms_arrays`.
"""

DEFAULTS = Defaults(_hash.DEFAULTS)
"""
Defaults of the parameters left ``None``, from the Rust binding.

The functions of this module share it, each taking the keys it has: the
search parameters of :func:`focal_mechanisms_arrays` (all but
``max_output`` and ``use_sp_ratios`` also of :func:`focal_mechanisms`);
``azimuth_uncertainty``, ``takeoff_uncertainty`` and ``depth_uncertainty``
of :func:`focal_mechanisms` only; the ``table_*`` keys of
:func:`takeoff_table`.
"""

#: Largest inputs of a call (more are a ValueError): ``max_events`` events
#: and ``max_output_rows`` rows of a result table.
LIMITS = MappingProxyType(dict(_hash.LIMITS))

STATUS = {
    0: "mechanism found",
    1: "too few observations",
    2: "azimuthal or takeoff angle gap too large",
    3: "no acceptable mechanism",
    4: "invalid observation, source depth or depth uncertainty",
}
"""
Meaning of the ``status`` codes of :func:`focal_mechanisms_arrays`.

Code 0 means a mechanism was found. The quality letter (E for code 2, F
for the others) is in the ``quality`` column.
"""


#: The search parameters of the binding, which fills their defaults.
_ENGINE_KEYWORDS = (
    "min_observations",
    "max_azimuthal_gap",
    "max_takeoff_gap",
    "grid_spacing",
    "n_trials",
    "max_mechanisms",
    "max_output",
    "bad_fraction",
    "max_distance",
    "cutoff_angle",
    "min_multiple_probability",
    "use_sp_ratios",
    "sp_noise",
    "seed",
    "legacy_hash_v12",
)
#: Those that :func:`focal_mechanisms` takes (it sets the other two).
_CATALOG_KEYWORDS = tuple(
    k for k in _ENGINE_KEYWORDS if k not in ("max_output", "use_sp_ratios")
)


def kernel() -> str:
    """
    Name of the grid-search kernel build in use: ``"avx2"`` or ``"baseline"``.

    On x86-64 the grid search is compiled twice, for the baseline
    instruction set and for AVX2 with FMA, and the best build the CPU runs
    is chosen. Both give bit-identical results. The environment variable
    ``ASEIS_HASH_KERNEL`` overrides the choice: ``auto`` (the default, also
    when unset or empty), ``baseline`` or ``avx2``, ignoring case and
    surrounding whitespace. It is read once per process, the first time
    this function or a focal mechanism computation runs; later changes to
    ``os.environ`` have no effect. Any other value, or ``avx2`` on a CPU
    without AVX2 and FMA, raises ``ValueError`` here and from every
    focal mechanism computation.
    """
    return _hash.kernel()


def takeoff_table(
    model: xr.Dataset,
    *,
    max_depth: float | None = None,
    max_distance: float | None = None,
    depth_step: float | None = None,
    distance_step: float | None = None,
    n_rays: int | None = None,
) -> TakeoffTable:
    """
    Trace P rays through a layered model and tabulate takeoff angles.

    Depths are in km below sea level, as in the model; the model's first
    depth is the surface where the rays arrive, and the table's source
    depths run from there to ``max_depth``. Distances run from 0 to
    ``max_distance``.

    Parameters
    ----------
    model : xarray.Dataset
        1D model (:func:`aseis.core.velocity.layered_model`) whose P
        velocities the rays are traced in.
    max_depth : float, default 100
        Deepest source depth of the table (km below sea level).
    max_distance : float, default 300
        Largest epicentral distance of the table (km).
    depth_step : float, default 2
        Spacing of the table's source depths (km).
    distance_step : float, default 2
        Spacing of the table's distances (km).
    n_rays : int, default 9000
        Number of rays traced.

    Returns
    -------
    TakeoffTable
        The table; its ``angles`` and ``takeoff()`` are in degrees from the
        downward vertical (QuakeML), NaN where no ray arrives.

    Notes
    -----
    Parameters left ``None`` take the ``table_*`` values of :data:`DEFAULTS`.
    A 3D model raises ``ValueError``: HASH supports 1D models only.
    """
    require_1d(model, "HASH", THREE_D_ALTERNATIVE)
    model = check_layered_model(model)
    top = model["depth"].values
    deepest = DEFAULTS["table_max_depth"] if max_depth is None else max_depth
    bottom = max(200.0, float(top[-1]) + 100.0, float(deepest) + 100.0)
    # (new arrays: the layers as a piecewise-linear profile)
    depth, vel = layer_nodes(model, bottom, "P")
    grid = dict(
        max_depth=max_depth,
        max_distance=max_distance,
        depth_step=depth_step,
        distance_step=distance_step,
        n_rays=n_rays,
    )
    return TakeoffTable(
        np.ascontiguousarray(depth, dtype=np.float64),
        np.ascontiguousarray(vel, dtype=np.float64),
        min_depth=float(top[0]),
        **{k: v for k, v in grid.items() if v is not None},
    )


def focal_mechanisms_arrays(
    azimuth,
    distance,
    polarity,
    impulsive,
    offsets,
    *,
    takeoff=None,
    azimuth_sigma=None,
    takeoff_sigma=None,
    tables: Sequence[TakeoffTable] | None = None,
    depth=None,
    depth_sigma=None,
    sp_ratio=None,
    stream=None,
    min_observations: int | None = None,
    max_azimuthal_gap: float | None = None,
    max_takeoff_gap: float | None = None,
    grid_spacing: float | None = None,
    n_trials: int | None = None,
    max_mechanisms: int | None = None,
    max_output: int | None = None,
    bad_fraction: float | None = None,
    max_distance: float | None = None,
    cutoff_angle: float | None = None,
    min_multiple_probability: float | None = None,
    use_sp_ratios: bool | None = None,
    sp_noise: float | None = None,
    seed: int | None = None,
    legacy_hash_v12: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict[str, np.ndarray]:
    """
    Focal mechanisms of many events from observation arrays.

    Observations of event ``i`` are ``offsets[i]:offsets[i + 1]``. Give
    one of two groups of ray inputs, all three of each: ``takeoff``,
    ``azimuth_sigma`` and ``takeoff_sigma`` (rays perturbed in every trial
    but the first by Gaussian errors of the sigmas), or ``tables``,
    ``depth`` and ``depth_sigma`` (rays traced in the tables, cycling
    through them, at depths perturbed in every trial but the first).

    Parameters
    ----------
    azimuth : array_like of float
        Source-to-station azimuth of each observation (degrees clockwise
        from north).
    distance : array_like of float
        Epicentral distance of each observation (km).
    polarity : array_like of int
        +1 (up), -1 (down) or 0 for an S/P ratio.
    impulsive : array_like of bool
        Impulsive onsets; emergent ones get half the weight.
    offsets : array_like of int
        Start of each event's observations, plus the total (length
        ``n_events + 1``).
    takeoff : array_like of float, optional
        Takeoff angle of each observation (degrees from the downward
        vertical, QuakeML).
    azimuth_sigma : array_like of float, optional
        Azimuth standard deviation of each observation (degrees).
    takeoff_sigma : array_like of float, optional
        Takeoff angle standard deviation of each observation (degrees).
    tables : sequence of TakeoffTable, optional
        Takeoff tables (:func:`takeoff_table`) to trace the rays in instead.
    depth : array_like of float, optional
        Source depth of each event, with ``tables`` (km below sea level).
    depth_sigma : array_like of float, optional
        Source depth standard deviation of each event, with ``tables`` (km;
        0 or less means 1 km, as in HASH).
    sp_ratio : array_like of float, optional
        log10 S/P ratio, one per observation; read only where polarity is 0.
    stream : array_like of int, optional
        Random stream of each event (default: its index); the same stream
        gives the same result in any batch.
    min_observations : int, default 8
        Fewer usable observations (polarities, plus S/P ratios with
        ``use_sp_ratios``) give status 1.
    max_azimuthal_gap : float, default 90
        Larger azimuthal gaps (degrees) give status 2.
    max_takeoff_gap : float, default 60
        Larger takeoff angle gaps (degrees) give status 2.
    grid_spacing : float, default 5
        Spacing of the grid of trial mechanisms (degrees, at least 1).
    n_trials : int, default 30
        Monte-Carlo trials of the rays; the first is unperturbed.
    max_mechanisms : int, default 500
        Most acceptable mechanisms used for the solution (a random subset
        beyond).
    max_output : int, default 500
        Most acceptable mechanisms returned per event.
    bad_fraction : float, default 0.1
        Assumed fraction of wrong polarities; sets the allowed misfits.
    max_distance : float, default 120
        Largest source-station distance used (km).
    cutoff_angle : float, default 45
        Angle (degrees) within which mechanisms count toward a solution's
        probability.
    min_multiple_probability : float, default 0.1
        Smallest probability of a further solution (multiple).
    use_sp_ratios : bool, default False
        Use S/P ratios, and only impulsive polarities, as HASH's driver 3.
    sp_noise : float, default 0.3
        Assumed noise of log10 S/P ratios.
    seed : int, default 0
        Seed of the random perturbations.
    legacy_hash_v12 : bool, default False
        Reproduce HASH v1.2's gap, misfit and probability bugs.

    Returns
    -------
    dict of str to numpy.ndarray
        Columns per event (``status``, see :data:`STATUS`, ``quality``,
        ``n_polarities``, ``n_sp_ratios``, ``azimuthal_gap``,
        ``takeoff_gap``, ``n_acceptable``, ``n_depth_above_table``,
        ``n_depth_below_table``, ``invalid_observation``), per solution
        (``solution_event``, ``strike``, ``dip``, ``rake``,
        ``fault_plane_uncertainty``, ``aux_plane_uncertainty``,
        ``probability``, ``misfit_fraction``, ``sp_misfit``,
        ``station_distribution_ratio``, ``solution_quality``), per
        acceptable mechanism (``acceptable_event``, ``acceptable_strike``,
        ``acceptable_dip``, ``acceptable_rake``) and per used observation
        (``used_event``, ``used_observation``, ``used_azimuth``,
        ``used_takeoff``, the latter from the downward vertical). Quality
        columns hold one-character strings (A to D, E or F).

    Notes
    -----
    Parameters left ``None`` take the value of :data:`DEFAULTS`. Arrays of
    the right dtype (float64, int64, bool) are used without copying.

    ``legacy_hash_v12`` reproduces HASH v1.2's integer-truncated gaps, its
    misfit and station distribution ratio weights (from a mechanism whose
    angles are read as radians) and its probability truncation. Without it
    the misfits, station distribution ratios and so the A to D grades
    differ from HASH v1.2 output (see the crate's PORTING.md); set it to
    compare with HASH v1.2 catalogs.
    """
    out = _hash.focal_mechanisms(
        as_1d(azimuth, np.float64, "azimuth"),
        as_1d(distance, np.float64, "distance"),
        as_1d(polarity, np.int64, "polarity"),
        as_1d(impulsive, np.bool_, "impulsive"),
        as_1d(offsets, np.int64, "offsets"),
        takeoff=as_1d(takeoff, np.float64, "takeoff"),
        azimuth_sigma=as_1d(azimuth_sigma, np.float64, "azimuth_sigma"),
        takeoff_sigma=as_1d(takeoff_sigma, np.float64, "takeoff_sigma"),
        tables=None if tables is None else list(tables),
        depth=as_1d(depth, np.float64, "depth"),
        depth_sigma=as_1d(depth_sigma, np.float64, "depth_sigma"),
        sp_ratio=as_1d(sp_ratio, np.float64, "sp_ratio"),
        stream=as_1d(stream, np.int64, "stream"),
        **DEFAULTS.collect(locals(), _ENGINE_KEYWORDS),
        _debug_input_addresses=_debug_input_addresses,
    )
    for key in ("quality", "solution_quality"):
        out[key] = out[key].view("S1").astype("U1")
    return out


def focal_mechanisms(
    catalog,
    stations: StationsLike | None = None,
    velocity_models: xr.Dataset | Sequence[xr.Dataset] | None = None,
    *,
    sp_ratios: pd.DataFrame | None = None,
    min_observations: int | None = None,
    max_azimuthal_gap: float | None = None,
    max_takeoff_gap: float | None = None,
    grid_spacing: float | None = None,
    n_trials: int | None = None,
    max_mechanisms: int | None = None,
    bad_fraction: float | None = None,
    max_distance: float | None = None,
    cutoff_angle: float | None = None,
    min_multiple_probability: float | None = None,
    sp_noise: float | None = None,
    azimuth_uncertainty: float | None = None,
    takeoff_uncertainty: float | None = None,
    depth_uncertainty: float | None = None,
    max_depth: float | None = None,
    seed: int | None = None,
    legacy_hash_v12: bool | None = None,
    output: str | None = None,
    inplace: bool = False,
    return_arrays: bool = False,
):
    """
    Compute focal mechanisms of a catalog with HASH (Hardebeck & Shearer).

    Each event's reference origin (preferred, else last) and its P picks
    with a positive or negative polarity are used; impulsive onsets weigh
    twice as much as emergent ones, and a pick without an ``onset`` counts
    as emergent. Picks of other phases, without a polarity or undecidable
    are not used. Rays come from one of two sources:

    * ``velocity_models`` given: takeoff angles are computed in these 1D
      models (see :func:`takeoff_table`; cycled through the trials) while
      the source depth is perturbed by its uncertainty, and azimuths and
      distances come from ``stations`` (by channel, else the station's
      first channel). This is HASH's own approach (hash_driver2). Origin
      depths are in metres below sea level, as in QuakeML, and the models'
      depths in km below sea level.
    * otherwise: the azimuth, takeoff angle (and its uncertainty, else
      ``takeoff_uncertainty``) and distance of the origin's arrival for each
      pick are used (as written by Hypoinverse or NonLinLoc), perturbed by
      ``azimuth_uncertainty`` and the takeoff angle uncertainty
      (hash_driver1). An arrival without a distance counts as 0 km, so
      ``max_distance`` never leaves it out. A pick without a usable arrival
      takes the ray of another P arrival at the same station.

    The first trial uses the unperturbed rays (or depth).

    Parameters
    ----------
    catalog : Catalog or EventTables
        Located events: an ObsPy or obsplus pydantic ``Catalog`` or
        ``Event``, or event tables (:class:`aseis.core.tables.EventTables`
        or a mapping of table names to DataFrames).
    stations : Inventory or DataFrame, optional
        Station coordinates, needed with ``velocity_models`` (see
        :func:`aseis.core.stations.channel_table`).
    velocity_models : xarray.Dataset or sequence of them, optional
        1D models (:func:`aseis.core.velocity.layered_model`) to compute
        takeoff angles in; without them the arrivals' rays are used. HASH
        supports 1D models only: for a 3D model, locate with
        :func:`aseis.nonlinloc.locate` and pass the located catalog without
        velocity models.
    sp_ratios : DataFrame, optional
        S/P ratio table; when given, only impulsive polarities are used.
    min_observations : int, default 8
        Fewest polarities (plus S/P ratios) for a mechanism.
    max_azimuthal_gap : float, default 90
        Largest azimuthal gap (degrees).
    max_takeoff_gap : float, default 60
        Largest takeoff angle gap (degrees).
    grid_spacing : float, default 5
        Spacing of the trial mechanism grid (degrees, at least 1).
    n_trials : int, default 30
        Monte-Carlo trials of the rays; the first is unperturbed.
    max_mechanisms : int, default 500
        Most acceptable mechanisms used for the solution (a random subset
        beyond).
    bad_fraction : float, default 0.1
        Assumed fraction of wrong polarities; sets the allowed misfits.
    max_distance : float, default 120
        Largest source-station distance used (km).
    cutoff_angle : float, default 45
        Angle (degrees) within which mechanisms count toward a solution's
        probability.
    min_multiple_probability : float, default 0.1
        Smallest probability of a further solution (multiple).
    sp_noise : float, default 0.3
        Assumed noise of log10 S/P ratios.
    azimuth_uncertainty : float, default 5
        Azimuth standard deviation without velocity models (degrees).
    takeoff_uncertainty : float, default 10
        Takeoff angle standard deviation without velocity models, unless the
        arrival has one (degrees).
    depth_uncertainty : float, default 1
        Source depth standard deviation with velocity models, unless the
        origin has one (km).
    max_depth : float, default 100
        Deepest source of the takeoff tables (km below sea level); deeper
        events are skipped.
    seed : int, default 0
        Seed of the random perturbations.
    legacy_hash_v12 : bool, default False
        Reproduce HASH v1.2's gap, misfit and probability bugs.
    output : str, optional
        ``"pydantic"``, ``"obspy"`` or ``"tables"``; by default the kind of
        ``catalog``.
    inplace : bool, default False
        Add the mechanisms to the events of ``catalog`` and return it.
    return_arrays : bool, default False
        Also return the dict of arrays of :func:`focal_mechanisms_arrays`
        (None when no event has a usable origin).

    Returns
    -------
    Catalog or EventTables
        The catalog with HASH focal mechanisms added: each event's solutions
        (the most likely one and its multiples), the most likely one as its
        preferred focal mechanism. With ``return_arrays``, the tuple
        ``(catalog, arrays)``.

    Raises
    ------
    ValueError
        If a parameter is invalid, ``velocity_models`` are given without
        ``stations``, or a velocity model is 3D.

    Warns
    -----
    EventSkippedWarning
        For events whose origin lacks a latitude, longitude or depth, or
        (with velocity models) whose source is below the takeoff tables.
    MechanismFailedWarning
        For events without a mechanism (too few observations, large gaps or
        no acceptable mechanism).
    DepthClampedWarning
        For events whose perturbed depths went below the tables, which
        clamps them as in HASH.
    MissingStationWarning
        For polarities and S/P ratios at stations without coordinates, which
        are not used.
    MissingRayWarning
        For picks without a ray at their station, which are not used (nor
        is an S/P ratio at such a station).
    RatioSkippedWarning
        For S/P ratios that are not positive numbers, or of no event in the
        catalog, which are not used.

    Notes
    -----
    Parameters left ``None`` take the value of :data:`DEFAULTS`. Parameters
    are checked before the catalog is read. For ``output`` and ``inplace``
    see :func:`aseis.core.tables.check_output`.

    Each event draws its random numbers from a stream derived from its
    resource id, so its result does not depend on the other events in the
    catalog or their order.

    ``sp_ratios`` has columns event_id (the event's resource id), network,
    station and sp_ratio (linear, corrected for site effects). With it,
    mechanisms are found from polarities and ratios together (hash_driver3).

    ``depth_uncertainty`` applies to origins without a depth uncertainty or
    with 0; their own, in metres, takes precedence. 0 or less means 1 km,
    as in HASH. Depths above the model's surface are clamped to it without
    a warning.

    Without ``legacy_hash_v12`` the misfits, station distribution ratios and
    grades differ from HASH v1.2's.

    Each kind of warning is one warning per call listing the event ids
    (station codes for :class:`MissingStationWarning`), except that
    :class:`RatioSkippedWarning` is one for each reason; all subclass
    :class:`HashWarning`, and the skipped and clamped kinds also the shared
    kinds of :mod:`aseis.core.warnings`. Rows that
    :func:`aseis.core.tables.to_tables` leaves out (all but the first of
    objects repeating a resource id within an event, times out of range)
    are reported with the shared
    :class:`aseis.core.warnings.DuplicateWarning` and
    :class:`aseis.core.warnings.TimeOutOfRangeWarning`, which are not
    :class:`HashWarning`.

    Results share unchanged objects with the input; deepcopy to edit them:
    an object output of the input's kind has a shallow copy of every event,
    with its own lists, holding the same picks, origins and other objects as
    ``catalog``, so a full copy of the catalog is avoided.

    Nodal plane 1 of each mechanism is the solution and plane 2 its
    auxiliary plane; the mechanism holds the azimuthal gap, the polarity
    count, the misfit fraction and the station distribution ratio. Its
    comment holds the rest, as text: ``"HASH quality <A-D>; probability
    <p>; fault plane uncertainty <deg> deg; auxiliary plane uncertainty
    <deg> deg; takeoff gap <deg> deg; acceptable mechanisms <n>; solution
    <k> of <n>"``, followed with S/P ratios by ``"; S/P ratios <n>, misfit
    <m>"`` (the number of ratios used and their mean absolute log10
    misfit).
    """
    output = T.check_output(output, source=catalog, inplace=inplace)
    model_list = models(velocity_models)
    if model_list and stations is None:
        raise ValueError("stations are needed when velocity_models are given")
    check_sp_ratios(sp_ratios)
    params: dict[str, Any] = DEFAULTS.collect(locals(), _CATALOG_KEYWORDS) | {
        "max_output": 0,
        "use_sp_ratios": sp_ratios is not None,
    }
    azimuth_uncertainty = float(
        DEFAULTS.value("azimuth_uncertainty", azimuth_uncertainty)
    )
    takeoff_uncertainty = float(
        DEFAULTS.value("takeoff_uncertainty", takeoff_uncertainty)
    )
    # Parameter errors (and bad tables) fail before the catalog is read.
    _hash.check_params(**params)
    tables = []
    if model_list:
        default = DEFAULTS["table_max_distance"]
        reach = (
            None if max_distance is None or max_distance <= default else max_distance
        )
        tables = [
            takeoff_table(m, max_depth=max_depth, max_distance=reach)
            for m in model_list
        ]
    inputs = collect(
        catalog,
        stations,
        bool(model_list),
        sp_ratios=sp_ratios,
        takeoff_uncertainty=takeoff_uncertainty,
        bottom=min(float(t.depths[-1]) for t in tables) if tables else None,
    )
    aw.warn_events(
        EventSkippedWarning,
        "skipped",
        inputs.skipped,
    )
    ev, obs = inputs.events, inputs.observations
    rays: dict = {}
    if tables:
        sigma = float(DEFAULTS.value("depth_uncertainty", depth_uncertainty))
        rays["tables"] = tables
        rays["depth"] = ev["depth"].to_numpy(dtype=np.float64)
        rays["depth_sigma"] = ev["depth_error"].fillna(sigma).to_numpy(np.float64)
    else:
        rays["takeoff"] = obs["takeoff"].to_numpy(dtype=np.float64)
        rays["azimuth_sigma"] = np.full(len(obs), azimuth_uncertainty)
        rays["takeoff_sigma"] = obs["takeoff_sigma"].to_numpy(dtype=np.float64)
    results, out = {}, None
    if len(ev):
        out = focal_mechanisms_arrays(
            obs["azimuth"].to_numpy(dtype=np.float64),
            obs["distance"].to_numpy(dtype=np.float64),
            obs["polarity"].to_numpy(dtype=np.int64),
            obs["impulsive"].to_numpy(dtype=np.bool_),
            inputs.offsets,
            sp_ratio=obs["log_sp"].to_numpy(dtype=np.float64),
            stream=ev["stream"].to_numpy(dtype=np.int64),
            **params,
            **rays,
        )
        results["focal_mechanisms"] = mechanism_rows(inputs, _solutions(out))
        ids = ev["event_id"].to_numpy(dtype=object)
        aw.warn_events(
            MechanismFailedWarning,
            "without a mechanism",
            [
                f"{ids[i]} ({out['quality'][i]}: {STATUS[int(code)]})"
                for i, code in enumerate(out["status"])
                if code
            ],
        )
        aw.warn_events(
            DepthClampedWarning,
            "with trial depths below the takeoff tables",
            [
                f"{ids[i]} ({n} trials)"
                for i, n in enumerate(out["n_depth_below_table"])
                if n
            ],
        )
    result = T.output_results(
        catalog, inputs.tables, results, output=output, inplace=inplace
    )
    return (result, out) if return_arrays else result


def _solutions(out: dict) -> pd.DataFrame:
    """The solution columns of :func:`mechanism_rows` from the binding's output."""
    ev = out["solution_event"]
    n_events = len(out["status"])
    first = np.searchsorted(ev, np.arange(n_events))
    return pd.DataFrame(
        {
            "event": ev,
            "solution": np.arange(len(ev)) - first[ev] + 1,
            "n_solutions": np.bincount(ev, minlength=n_events)[ev],
            "strike": out["strike"],
            "dip": out["dip"],
            "rake": out["rake"],
            "fault_plane_uncertainty": out["fault_plane_uncertainty"],
            "aux_plane_uncertainty": out["aux_plane_uncertainty"],
            "n_polarities": out["n_polarities"][ev],
            "n_sp_ratios": out["n_sp_ratios"][ev],
            "misfit": out["misfit_fraction"],
            "sp_misfit": out["sp_misfit"],
            "station_distribution_ratio": out["station_distribution_ratio"],
            "probability": out["probability"],
            "azimuthal_gap": out["azimuthal_gap"][ev],
            "takeoff_gap": out["takeoff_gap"][ev],
            "n_acceptable": out["n_acceptable"][ev],
            "quality": out["solution_quality"],
        }
    )
