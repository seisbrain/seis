"""Focal mechanisms from P polarities (and S/P ratios) with the HASH rewrite."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from seis._seis import hash as _hash
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import as_1d
from seis.core._fixed_depths import ASSIGNED, fixed_depths
from seis.core._params import Defaults
from seis.core.stations import StationsLike
from seis.core.velocity import layer_nodes
from seis.source.hash._catalog import (
    Inputs,
    check_sp_ratios,
    checked_model,
    collect,
    mechanism_rows,
    models,
)
from seis.warnings import (
    DepthClampedWarning,
    EventSkippedWarning,
    MechanismFailedWarning,
    PolarityCoverageWarning,
    PoorFitWarning,
)

#: A 1D velocity model or a file of one.
ModelLike = pd.DataFrame | str | os.PathLike

TakeoffTable = _hash.TakeoffTable
"""
Takeoff angle table of a 1D P velocity model (HASH MK_TABLE).

`takeoff_table()` builds one from a velocity model; the class itself
takes the profile as arrays:
``TakeoffTable(depth, velocity, *, min_depth=None, max_depth=None,
depth_spacing=None, min_distance=None, max_distance=None, distance_spacing=None,
n_rays=None)``. ``depth`` (m below sea level, non-decreasing; the first is
the surface where the rays arrive; equal depths mark interfaces) and
``velocity`` (m/s) are points of a profile whose velocity varies
exponentially between them. The table covers source depths ``min_depth``
(not above the first ``depth``) to ``max_depth`` (m below sea level) in
``depth_spacing`` steps and epicentral distances ``min_distance`` to
``max_distance`` (m) in ``distance_spacing`` steps, tracing ``n_rays`` rays;
``None`` takes the ``table_*`` values of `DEFAULTS`.

The table's ``depths`` and ``distances`` (read-only, not copied) label the
columns and rows of ``angles``, the takeoff angles in degrees from the
downward vertical (QuakeML), NaN where no ray arrives.
``takeoff(distance, depth)`` interpolates them as HASH's GET_TTS and
returns the angles and how each was found (0 none, 1 interpolated,
2 extrapolated). Pass tables to `focal_mechanisms_arrays()`.
"""

DEFAULTS = Defaults(_hash.DEFAULTS)
"""
Defaults of the parameters left ``None``, from the Rust binding.

The functions of this module share it, each taking the keys it has: the
search parameters of `focal_mechanisms_arrays()` (all but
``max_output`` and ``use_sp_ratios`` also of `focal_mechanisms()`);
``azimuth_uncertainty``, ``takeoff_uncertainty`` and ``depth_uncertainty``
of `focal_mechanisms()` and `focal_mechanism_inputs()`; the
``table_*`` keys of `takeoff_table()`.
"""

LIMITS = MappingProxyType(dict(_hash.LIMITS))
"""
Largest inputs of a call (more are a ValueError): ``max_events`` events
and ``max_output_rows`` rows of a result table.
"""

STATUS = {
    0: "mechanism found",
    1: "too few observations",
    2: "azimuthal or takeoff angle gap too large",
    3: "no acceptable mechanism",
    4: "invalid observation, source depth or depth uncertainty",
}
"""
Meaning of the ``status`` codes of `focal_mechanisms_arrays()`.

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
    "max_station_distance",
    "cutoff_angle",
    "min_multiple_probability",
    "use_sp_ratios",
    "sp_noise",
    "seed",
    "legacy_hash_v12",
)
#: Those that `focal_mechanisms()` takes (it sets the other two).
_CATALOG_KEYWORDS = tuple(
    k for k in _ENGINE_KEYWORDS if k not in ("max_output", "use_sp_ratios")
)


def kernel() -> str:
    """
    Name of the grid-search kernel build in use: ``"avx2"`` or ``"baseline"``.

    On x86-64 the grid search is compiled twice, for the baseline
    instruction set and for AVX2 with FMA, and the best build the CPU runs
    is chosen. Both give bit-identical results. The environment variable
    ``SEIS_HASH_KERNEL`` overrides the choice: ``auto`` (the default, also
    when unset or empty), ``baseline`` or ``avx2``, ignoring case and
    surrounding whitespace. It is read once per process, the first time
    this function or a focal mechanism computation runs; later changes to
    ``os.environ`` have no effect. Any other value, or ``avx2`` on a CPU
    without AVX2 and FMA, raises ``ValueError`` here and from every
    focal mechanism computation.
    """
    return _hash.kernel()


def takeoff_table(
    velocity_model: ModelLike,
    *,
    max_depth: float | None = None,
    max_distance: float | None = None,
    depth_spacing: float | None = None,
    distance_spacing: float | None = None,
    n_rays: int | None = None,
) -> TakeoffTable:
    """
    Trace P rays through a layered model and tabulate takeoff angles.

    Depths are in m below sea level, as in the model; the model's first
    depth is the surface where the rays arrive, and the table's source
    depths run from there to ``max_depth``. Distances run from 0 to
    ``max_distance``.

    Parameters
    ----------
    velocity_model : pandas.DataFrame or path
        1D model (`seis.core.velocity.layered_model()`) whose P
        velocities the rays are traced in, or a file of one
        (`seis.io.read_velocity_model()`).
    max_depth : float, default 100000
        Deepest source depth of the table (m below sea level).
    max_distance : float, default 300000
        Largest epicentral distance of the table (m).
    depth_spacing : float, default 2000
        Spacing of the table's source depths (m).
    distance_spacing : float, default 2000
        Spacing of the table's distances (m).
    n_rays : int, default 9000
        Number of rays traced.

    Returns
    -------
    TakeoffTable
        The table; its ``angles`` and ``takeoff()`` are in degrees from the
        downward vertical (QuakeML), NaN where no ray arrives.

    Notes
    -----
    Parameters left ``None`` take the ``table_*`` values of `DEFAULTS`.
    A 3D model raises ``ValueError``: HASH supports 1D models only.
    """
    model = checked_model(velocity_model)
    top = model["depth"].values
    deepest = DEFAULTS["table_max_depth"] if max_depth is None else max_depth
    bottom = max(200e3, float(top[-1]) + 100e3, float(deepest) + 100e3)
    # (new arrays: the layers as a piecewise-linear profile)
    depth, vel = layer_nodes(model, bottom, "P")
    grid = dict(
        max_depth=max_depth,
        max_distance=max_distance,
        depth_spacing=depth_spacing,
        distance_spacing=distance_spacing,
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
    log_sp_ratio=None,
    random_stream=None,
    event_id=None,
    min_observations: int | None = None,
    max_azimuthal_gap: float | None = None,
    max_takeoff_gap: float | None = None,
    grid_spacing: float | None = None,
    n_trials: int | None = None,
    max_mechanisms: int | None = None,
    max_output: int | None = None,
    bad_fraction: float | None = None,
    max_station_distance: float | None = None,
    cutoff_angle: float | None = None,
    min_multiple_probability: float | None = None,
    use_sp_ratios: bool | None = None,
    sp_noise: float | None = None,
    seed: int | None = None,
    legacy_hash_v12: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict[str, np.ndarray]:
    r"""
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
        Epicentral distance of each observation (m).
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
        Takeoff tables (`takeoff_table()`) to trace the rays in instead.
    depth : array_like of float, optional
        Source depth of each event, with ``tables`` (m below sea level).
    depth_sigma : array_like of float, optional
        Source depth standard deviation of each event, with ``tables`` (m;
        0 or less means 1000 m, as in HASH).
    log_sp_ratio : array_like of float, optional
        log10 of the S/P amplitude ratio, corrected for site effects, one
        per observation; read only where polarity is 0. (The `sp_ratio`
        column of the `sp_ratios` table of `focal_mechanisms()` is the
        linear ratio.)
    random_stream : array_like of int, optional
        Random stream of each event (default: its index); the same stream
        gives the same result in any batch.
    event_id : array_like, optional
        A label of each event (any values, one per event), returned as the
        `event_id` column of the per-event results;
        `focal_mechanism_inputs()` gives the events' ids.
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
    max_station_distance : float, default 120000
        Largest distance (m) from the event of a station used; ``inf`` for no
        limit.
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
        Columns per event (``status``, see `STATUS`, ``quality``,
        ``event_id`` when given,
        ``n_polarities``, ``n_sp_ratios``, ``azimuthal_gap`` and
        ``takeoff_gap`` (degrees), ``n_acceptable``, ``n_depth_above_table``,
        ``n_depth_below_table``, ``invalid_observation``), per solution
        (``solution_event``, ``strike``, ``dip``, ``rake`` (degrees, Aki &
        Richards), ``fault_plane_uncertainty``, ``aux_plane_uncertainty``
        (degrees),
        ``probability``, ``misfit_fraction``, ``sp_misfit``,
        ``station_distribution_ratio``, ``solution_quality``), per
        acceptable mechanism (``acceptable_event``, ``acceptable_strike``,
        ``acceptable_dip``, ``acceptable_rake``; degrees) and per used
        observation (``used_event``, ``used_observation``, ``used_azimuth``
        (degrees clockwise from north) and ``used_takeoff`` (degrees from
        the downward vertical)). Quality
        columns hold one-character strings (A to D, E or F).

    Notes
    -----
    Parameters left ``None`` take the value of `DEFAULTS`. Arrays of
    the right dtype (float64, int64, bool) are used without copying.

    ``legacy_hash_v12`` reproduces HASH v1.2's integer-truncated gaps, its
    misfit and station distribution ratio weights (from a mechanism whose
    angles are read as radians) and its probability truncation. Without it
    the misfits, station distribution ratios and so the A to D grades
    differ from HASH v1.2 output (see the crate's PORTING.md); set it to
    compare with HASH v1.2 catalogs.

    For $N$ polarities, $\epsilon_p$ = ``bad_fraction``,
    $N_\mathrm{tot} = \max(\mathrm{round}(\epsilon_p N), 2)$ and
    $N_\mathrm{extra} = \max(\mathrm{round}(\epsilon_p N/2), 2)$. In each
    trial a grid mechanism is acceptable when its impulsive misfits are at
    most $\max(N_\mathrm{tot}, n_\mathrm{min} + N_\mathrm{extra})$, with
    $n_\mathrm{min}$ the trial's fewest, and its total misfits at most
    $\max(L, n_* + N_\mathrm{extra})$, with $n_*$ the fewest total misfits
    among the mechanisms with $n_\mathrm{min}$ and $L$ equal to
    $N_\mathrm{tot}$ if $n_\mathrm{min} = 0$, else $N$. With S/P ratios
    (impulsive polarities only) its polarity misfits must be at most
    $\max(N_\mathrm{tot}, n_\mathrm{min} + N_\mathrm{extra})$ and its
    summed absolute log10 ratio misfit at most
    $\max(Q_\mathrm{tot}, q_\mathrm{min} + Q_\mathrm{extra})$, with
    $Q_\mathrm{tot} = \max(N_\mathrm{SP} \epsilon_r, 2)$ and
    $Q_\mathrm{extra} = \max(N_\mathrm{SP} \epsilon_r / 2, 2)$ for
    $N_\mathrm{SP}$ ratios and $\epsilon_r$ = ``sp_noise``; if no mechanism
    meets both, $q_\mathrm{min}$ is taken over those meeting the polarity
    limit.
    ``probability`` is the fraction of the acceptable mechanisms used that
    remain when the farthest from their average are removed, one at a
    time, until all lie within ``cutoff_angle`` of it;
    ``fault_plane_uncertainty`` and ``aux_plane_uncertainty`` are the RMS
    angles (degrees) of all their fault normals and slip vectors from the
    solution's. With the unperturbed rays,

    $$
    F = \frac{\sum_{k\ \mathrm{misfit}} w_k}{\sum_k w_k}, \qquad
    \mathrm{STDR} = \frac{\sum_k w_k}{\sum_k c_k}, \qquad
    w_k = c_k \sqrt{|\sin 2\theta_k \cos\psi_k|}
    $$

    are ``misfit_fraction`` and ``station_distribution_ratio``, where
    $\theta_k$ is the angle of ray $k$ from the fault normal, $\psi_k$ the
    angle of its projection on the fault plane from the slip, and $c_k$ is
    1 for impulsive and 0.5 for emergent polarities (1 for all with S/P
    ratios, whose rays then count in the STDR too). The grades A to D
    combine the probability, the mean of the two plane uncertainties and,
    without S/P ratios, these two; the thresholds are in
    [About HASH](../about/hash.qmd#method).
    """
    offsets = as_1d(offsets, np.int64, "offsets")
    labels = None if event_id is None else np.asarray(event_id)
    n_events = 0 if offsets is None else len(offsets) - 1
    if labels is not None and (labels.ndim != 1 or len(labels) != n_events):
        raise ValueError(
            f"event_id: one label per event is needed ({max(n_events, 0)}), "
            f"got shape {labels.shape}"
        )
    out = _hash.focal_mechanisms(
        as_1d(azimuth, np.float64, "azimuth"),
        as_1d(distance, np.float64, "distance"),
        as_1d(polarity, np.int64, "polarity"),
        as_1d(impulsive, np.bool_, "impulsive"),
        offsets,
        takeoff=as_1d(takeoff, np.float64, "takeoff"),
        azimuth_sigma=as_1d(azimuth_sigma, np.float64, "azimuth_sigma"),
        takeoff_sigma=as_1d(takeoff_sigma, np.float64, "takeoff_sigma"),
        tables=None if tables is None else list(tables),
        depth=as_1d(depth, np.float64, "depth"),
        depth_sigma=as_1d(depth_sigma, np.float64, "depth_sigma"),
        log_sp_ratio=as_1d(log_sp_ratio, np.float64, "log_sp_ratio"),
        random_stream=as_1d(random_stream, np.int64, "random_stream"),
        **DEFAULTS.collect(locals(), _ENGINE_KEYWORDS),
        _debug_input_addresses=_debug_input_addresses,
    )
    for key in ("quality", "solution_quality"):
        out[key] = out[key].view("S1").astype("U1")
    if labels is not None:
        out["event_id"] = labels
    return out


def focal_mechanism_inputs(
    catalog,
    stations: StationsLike | None = None,
    velocity_models: ModelLike | Sequence[ModelLike] | None = None,
    *,
    sp_ratios: pd.DataFrame | None = None,
    max_station_distance: float | None = None,
    azimuth_uncertainty: float | None = None,
    takeoff_uncertainty: float | None = None,
    depth_uncertainty: float | None = None,
    max_depth: float | None = None,
) -> dict[str, Any]:
    """
    The arrays `focal_mechanisms()` runs `focal_mechanisms_arrays()` on.

    The arrays are returned as the keywords of `focal_mechanisms_arrays()`.
    `focal_mechanisms_arrays(**inputs, ...)`, with the search parameters of
    the `focal_mechanisms()` call (`max_station_distance` again among them), gives
    the result `focal_mechanisms()` turns into focal mechanisms, as named
    arrays: per event its `event_id`, `status`, `quality`, `azimuthal_gap`,
    `takeoff_gap`, `n_acceptable`; per solution its `probability`, plane
    uncertainties, `misfit_fraction`, `sp_misfit`,
    `station_distribution_ratio` and `solution_quality`. Events are in
    catalog order, as `focal_mechanisms()` reads and selects them (with the
    same warnings for skipped events and observations).

    Parameters
    ----------
    catalog : Catalog or EventTables
        Located events, as for `focal_mechanisms()`.
    stations : Inventory or DataFrame, optional
        Station coordinates, needed with `velocity_models`.
    velocity_models : pandas.DataFrame, path, or sequence of them, optional
        1D models, or files of them (`seis.io.read_velocity_model()`), to
        compute takeoff angles in; without them the arrivals' rays are used.
    sp_ratios : DataFrame, optional
        S/P ratio table (column `sp_ratio`, linear), as for
        `focal_mechanisms()`.
    max_station_distance : float, default 120000
        Largest distance (m) from the event of a station used, ``inf`` for no
        limit; with velocity models, the takeoff tables reach at least
        this far.
    azimuth_uncertainty : float, default 5
        Azimuth standard deviation without velocity models (degrees).
    takeoff_uncertainty : float, default 10
        Takeoff angle standard deviation without velocity models, unless the
        arrival has one (degrees).
    depth_uncertainty : float, default 1000
        Source depth standard deviation with velocity models, unless the
        origin has one (m).
    max_depth : float, default 100000
        Deepest source of the takeoff tables (m below sea level); deeper
        events are skipped.

    Returns
    -------
    dict
        `azimuth`, `distance`, `polarity`, `impulsive`, `offsets`,
        `log_sp_ratio` (log10 of the `sp_ratio` column of `sp_ratios`, 0
        for polarities), `random_stream` (each event's random stream, from its
        picks: `seis.core.tables.stream_ids()`), `event_id` (the events'
        ids) and `use_sp_ratios` (whether `sp_ratios` were given), and the
        rays: `tables`, `depth`
        and `depth_sigma` with velocity models, else `takeoff`,
        `azimuth_sigma` and `takeoff_sigma`. With velocity models the
        takeoff angles are traced in every trial; those at each event's
        depth are the result's `used_takeoff` (observation
        `used_observation`), or
        `tables[0].takeoff(distance, np.repeat(depth, np.diff(offsets)))`.
        The tables pickle.

    Raises
    ------
    ValueError
        If a model, the S/P ratio table or `max_station_distance` is invalid, or
        `velocity_models` are given without `stations`.

    Examples
    --------
    >>> import seis.source.hash as hash
    >>> from seis import examples
    >>> ds = examples.make_synthetic(n_events=2, seed=1)
    >>> inputs = hash.focal_mechanism_inputs(ds.catalog, ds.inventory, ds.model)
    >>> out = hash.focal_mechanisms_arrays(**inputs)
    >>> len(out["event_id"]), len(out["quality"])
    (2, 2)
    """
    return _gather(
        catalog,
        stations,
        velocity_models,
        DEFAULTS.collect(locals(), ("max_station_distance",)),
        sp_ratios=sp_ratios,
        max_station_distance=max_station_distance,
        azimuth_uncertainty=azimuth_uncertainty,
        takeoff_uncertainty=takeoff_uncertainty,
        depth_uncertainty=depth_uncertainty,
        max_depth=max_depth,
    )[1]


def _gather(
    catalog,
    stations,
    velocity_models,
    params: dict[str, Any],
    *,
    sp_ratios,
    max_station_distance,
    azimuth_uncertainty,
    takeoff_uncertainty,
    depth_uncertainty,
    max_depth,
) -> tuple[Inputs, dict[str, Any]]:
    """
    The events and observations of a catalog (`collect()`, with the
    `EventSkippedWarning`) and the keywords of `focal_mechanisms_arrays()`
    they make, for `focal_mechanisms()` and `focal_mechanism_inputs()`.

    The models (tables or files), the S/P ratio table and the search
    parameters ``params`` are checked first, before the catalog is read.
    """
    model_list = models(velocity_models)
    if model_list and stations is None:
        raise ValueError("stations are needed when velocity_models are given")
    check_sp_ratios(sp_ratios)
    # Parameter errors (and bad tables) fail before the catalog is read.
    _hash.check_params(**params)
    azimuth_uncertainty = float(
        DEFAULTS.value("azimuth_uncertainty", azimuth_uncertainty)
    )
    takeoff_uncertainty = float(
        DEFAULTS.value("takeoff_uncertainty", takeoff_uncertainty)
    )
    tables = []
    if model_list:
        reach = DEFAULTS["table_max_distance"]
        if max_station_distance not in (None, math.inf):
            reach = max(reach, max_station_distance)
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
    _warn.warn_events(EventSkippedWarning, "left out", inputs.skipped)
    ev, obs = inputs.events, inputs.observations
    if tables and max_station_distance == math.inf:
        farthest = float(obs["distance"].max())
        if farthest > reach:
            tables = [
                takeoff_table(m, max_depth=max_depth, max_distance=farthest)
                for m in model_list
            ]
    arrays: dict[str, Any] = {
        "azimuth": obs["azimuth"].to_numpy(dtype=np.float64),
        "distance": obs["distance"].to_numpy(dtype=np.float64),
        "polarity": obs["polarity"].to_numpy(dtype=np.int64),
        "impulsive": obs["impulsive"].to_numpy(dtype=np.bool_),
        "offsets": inputs.offsets,
        "log_sp_ratio": obs["log_sp"].to_numpy(dtype=np.float64),
        "random_stream": ev["random_stream"].to_numpy(dtype=np.int64),
        "event_id": ev["event_id"].to_numpy(dtype=object),
        "use_sp_ratios": sp_ratios is not None,
    }
    if tables:
        sigma = float(DEFAULTS.value("depth_uncertainty", depth_uncertainty))
        arrays["tables"] = tables
        arrays["depth"] = ev["depth"].to_numpy(dtype=np.float64)
        arrays["depth_sigma"] = ev["depth_error"].fillna(sigma).to_numpy(np.float64)
    else:
        arrays["takeoff"] = obs["takeoff"].to_numpy(dtype=np.float64)
        arrays["azimuth_sigma"] = np.full(len(obs), azimuth_uncertainty)
        arrays["takeoff_sigma"] = obs["takeoff_sigma"].to_numpy(dtype=np.float64)
    return inputs, arrays


def _failure(out: dict, i, params: dict) -> str:
    """Event ``i`` of a result without a mechanism, its quality and why;
    for a gap, the gaps and their limits (``params``, else the defaults)."""
    code = int(out["status"][i])
    text = f"{out['event_id'][i]} ({out['quality'][i]}: {STATUS[code]}"
    if code == 2:
        limit = {
            k: float(DEFAULTS.value(k, params.get(k)))
            for k in ("max_azimuthal_gap", "max_takeoff_gap")
        }
        text += (
            f"; azimuthal gap {out['azimuthal_gap'][i]:.1f} deg "
            f"(max {limit['max_azimuthal_gap']:g}), "
            f"takeoff gap {out['takeoff_gap'][i]:.1f} deg "
            f"(max {limit['max_takeoff_gap']:g})"
        )
    return text + ")"


def focal_mechanisms(
    catalog,
    stations: StationsLike | None = None,
    velocity_models: ModelLike | Sequence[ModelLike] | None = None,
    *,
    sp_ratios: pd.DataFrame | None = None,
    min_observations: int | None = None,
    max_azimuthal_gap: float | None = None,
    max_takeoff_gap: float | None = None,
    grid_spacing: float | None = None,
    n_trials: int | None = None,
    max_mechanisms: int | None = None,
    bad_fraction: float | None = None,
    max_station_distance: float | None = None,
    cutoff_angle: float | None = None,
    min_multiple_probability: float | None = None,
    sp_noise: float | None = None,
    azimuth_uncertainty: float | None = None,
    takeoff_uncertainty: float | None = None,
    depth_uncertainty: float | None = None,
    max_depth: float | None = None,
    seed: int | None = None,
    legacy_hash_v12: bool | None = None,
):
    r"""
    Compute focal mechanisms of a catalog with HASH (Hardebeck & Shearer).

    Each event's reference origin (preferred, else last) and its P picks
    with a positive or negative polarity are used; impulsive onsets weigh
    twice as much as emergent ones, and a pick without an ``onset`` counts
    as emergent (with ``sp_ratios`` as impulsive). Picks of other phases,
    without a polarity or undecidable are not used, nor are rejected ones
    (``evaluation_status``). A station
    counts once an event, with its first such pick
    (`seis.core.select.first_picks()`), which needs no time: HASH reads none.
    Rays come from one of two sources:

    * ``velocity_models`` given: takeoff angles are computed in these 1D
      models (see `takeoff_table()`; cycled through the trials) while
      the source depth is perturbed by its uncertainty, and azimuths and
      distances come from ``stations`` (the receiver of each pick,
      `seis.core.stations.StationLookup`). This is HASH's own approach
      (hash_driver2). Origin depths and the models' depths are in m below sea level.
    * otherwise: the azimuth, takeoff angle (and its uncertainty, else
      ``takeoff_uncertainty``) and distance of the origin's arrival for each
      pick are used (as written by Hypoinverse or NonLinLoc), perturbed by
      ``azimuth_uncertainty`` and the takeoff angle uncertainty
      (hash_driver1). The azimuth is the ray's take-off azimuth where the
      arrival has one (NonLinLoc's, which differs from the station azimuth
      in 3D models; ``takeoff_azimuth`` in the event tables, ``extra`` in
      ObsPy), else the station azimuth. An arrival without a distance counts
      as 0 m, so ``max_station_distance`` never leaves it out. A pick without a
      usable arrival takes the ray of another P arrival at the same station.
      Relocated origins (`seis.locate.hypodd.relocate()`,
      `seis.locate.growclust.relocate()`) have arrivals without takeoff
      angles: give ``stations`` and ``velocity_models`` for them.

    The first trial uses the unperturbed rays (or depth).

    Parameters
    ----------
    catalog : Catalog or EventTables
        Located events: an ObsPy or pydantic ``Catalog`` or
        ``Event``, or event tables (`seis.core.tables.EventTables`
        or a mapping of table names to DataFrames).
    stations : Inventory or DataFrame, optional
        Station coordinates, needed with ``velocity_models`` (see
        `seis.core.stations.channel_table()`).
    velocity_models : pandas.DataFrame, path, or sequence of them, optional
        1D models (`seis.core.velocity.layered_model()`), or files of
        them (`seis.io.read_velocity_model()`), to compute takeoff
        angles in; without them the arrivals' rays are used. HASH
        supports 1D models only: for a 3D model, locate with
        `seis.locate.nonlinloc.locate()` and pass the located catalog without
        velocity models.
    sp_ratios : DataFrame, optional
        S/P ratio table; when given, the polarities of emergent picks are not
        used, those of picks without an ``onset`` are.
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
    max_station_distance : float, default 120000
        Largest distance (m) from the event of a station used; ``inf`` for no
        limit.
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
    depth_uncertainty : float, default 1000
        Source depth standard deviation with velocity models, unless the
        origin has one (m). An origin's depth uncertainty becomes a standard
        deviation by its confidence level (`depth_errors.confidence_level`):
        a 95% uncertainty is divided by 1.96, a 50% one (GrowClust's
        bootstrap median absolute deviation) multiplied by 1.4826, and one
        without a level is used as it is. Arrivals' takeoff angle
        uncertainties are converted the same way.
    max_depth : float, default 100000
        Deepest source of the takeoff tables (m below sea level); deeper
        events are skipped.
    seed : int, default 0
        Seed of the random perturbations.
    legacy_hash_v12 : bool, default False
        Reproduce HASH v1.2's gap, misfit and probability bugs.

    Returns
    -------
    Catalog or EventTables
        The catalog, of the kind of ``catalog``, with HASH focal mechanisms
        added: each event's solutions (the most likely one and its
        multiples), the most likely one as its preferred focal mechanism.
        `focal_mechanisms_arrays()` gives the raw arrays.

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
        no acceptable mechanism); for a gap, with the event's azimuthal and
        takeoff angle gaps and their limits.
    DepthClampedWarning
        For events whose perturbed depths went below the tables, which
        clamps them as the reference driver does (HASH's sample drivers
        would use an angle of 999 degrees).
    DuplicatePickWarning
        For further polarities of an event at a station, which are not used.
    PickSkippedWarning
        For rejected P picks, and picks without a station code or of a phase
        seis does not know, which are not used.
    PoorFitWarning
        For events whose S/P ratios misfit their mechanism by far more than
        ``sp_noise``, as P/S ratios or logarithms do. They can have a good
        grade. Not with ``legacy_hash_v12``, whose misfits are those of a
        wrong mechanism.
        Another for events with a mechanism whose depth no location found: of the depth
        type ``"operator assigned"``, or exactly the depth of many others; and,
        with velocity models, for those less than 100 m below the top of a model
        or above it, as depths in km are that were read as metres. With
        them, a depth uncertainty of 5000 m or more lets the grade show it, and
        gives no warning.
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
    Parameters left ``None`` take the value of `DEFAULTS`. Parameters
    are checked before the catalog is read. ``catalog`` is not changed (see
    Returns for what results share).

    Each event draws its random numbers from ``seed`` and a stream derived
    from its picks (`seis.core.tables.stream_ids()`), not from resource
    ids, so its result does not depend on the other events in the catalog,
    their order or their ids. (`focal_mechanisms_arrays()` uses each
    event's position unless given ``random_stream``.)

    ``sp_ratios`` has columns event_id (the event's resource id), network,
    station and sp_ratio (linear, corrected for site effects). With it,
    mechanisms are found from polarities and ratios together (hash_driver3).

    ``depth_uncertainty`` applies to origins without a depth uncertainty or
    with 0; their own, as a standard deviation, takes precedence. 0 or less
    means 1000 m, as in HASH. Trial depths above the model's surface are
    clamped to it without a warning. Give depths that were fixed, not found,
    the error they may have, 5000 m or more: with 1000 m a mechanism from a
    wrong depth can be graded A.

    An uncertainty $u$ given at confidence level $p$ (%) becomes the
    standard deviation

    $$
    \sigma = \frac{u}{\Phi^{-1}\!\left(\tfrac{1}{2} + \tfrac{p}{200}\right)},
    $$

    where $\Phi^{-1}$ is the standard normal quantile function: 1.959964 at
    95%, 0.674490 at 50% (so $\sigma = 1.4826\,u$ for a median absolute
    deviation). An uncertainty at a one-sigma level (within 0.05 of
    68.2689%, as 68.27 and 68.3 are), without a level or with one outside
    0 to 100% is used as it is. See
    [About the shared methods](../about/shared_methods.qmd).

    Without ``legacy_hash_v12`` the misfits, station distribution ratios and
    grades differ from HASH v1.2's.

    Each kind of warning is one warning per call listing the event ids
    (station codes for `MissingStationWarning`), except that
    `RatioSkippedWarning` is one for each reason. Rows that
    `seis.core.tables.to_tables()` leaves out (all but the first of
    objects repeating a resource id within an event, times out of range)
    are reported with a `DuplicateWarning` and a `TimeOutOfRangeWarning`.

    An ObsPy result is immutable (`seis.core.to_catalog()`) and shares
    unchanged objects (picks, origins, ...) with ``catalog``, so a full copy
    of the catalog is avoided; `seis.core.to_obspy()` gives an editable
    copy. A pydantic result shares them too: deepcopy it to edit them.

    Nodal plane 1 of each mechanism is the solution and plane 2 its
    auxiliary plane; the mechanism holds the azimuthal gap, the polarity
    count, the misfit fraction and the station distribution ratio. The P,
    T and N axes of the double couple (azimuth, and plunge below the
    horizontal, in degrees), the quality grade, the probability and the
    number of acceptable mechanisms are seis's own fields: columns of the
    focal-mechanism table (``t_azimuth``, ``t_plunge``, ``p_*``, ``n_*``,
    ``quality``, ``probability``, ``n_acceptable``; see
    `seis.core.tables.EventTables`), ``extra`` in ObsPy, tagged comments
    in pydantic. The axes are not ``principal_axes``: QuakeML
    requires each axis's length (an eigenvalue in N·m), which needs a
    moment HASH does not give, so the catalog's QuakeML stays valid. The
    comment holds the grade, probability and count too, with the rest, as
    text: ``"HASH quality <A-D>; probability
    <p>; fault plane uncertainty <deg> deg; auxiliary plane uncertainty
    <deg> deg; takeoff gap <deg> deg; acceptable mechanisms <n>; solution
    <k> of <n>"``, followed with S/P ratios by ``"; S/P ratios <n>, misfit
    <m>"`` (the number of ratios used and their mean absolute log10
    misfit). For every statistic as a number, run
    `focal_mechanisms_arrays()` on `focal_mechanism_inputs()`, which gives
    each as a named array with the event ids.

    A mechanism whose polarities are almost all of one sign (at least 90%),
    or whose rays span less than 15 degrees of takeoff, is kept with a
    `PolarityCoverageWarning`: one-sided polarities (a mine collapse is
    all down) bound the P or T axis, not the planes, and a narrow ring
    samples one cone of the focal sphere.

    Examples
    --------
    ```python
    import seis.source.hash as hash
    import seis.locate.hypoinverse as hypo
    from seis import examples

    ex = examples.load()  # one mechanism: strike 30, dip 60, rake 90
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    mechanisms = hash.focal_mechanisms(located, ex.inventory, ex.model)
    fm = mechanisms.focal_mechanisms.query("preferred").iloc[0]
    print(f"strike {fm.strike_1:.0f}, dip {fm.dip_1:.0f}, rake {fm.rake_1:.0f}")
    ```

    More in the [HASH guide](../user-guide/hash.qmd).
    """
    T.check_input(catalog)
    params: dict[str, Any] = DEFAULTS.collect(locals(), _CATALOG_KEYWORDS) | {
        "max_output": 0
    }
    inputs, arrays = _gather(
        catalog,
        stations,
        velocity_models,
        params,
        sp_ratios=sp_ratios,
        max_station_distance=max_station_distance,
        azimuth_uncertainty=azimuth_uncertainty,
        takeoff_uncertainty=takeoff_uncertainty,
        depth_uncertainty=depth_uncertainty,
        max_depth=max_depth,
    )
    results = {}
    if len(inputs.events):
        out = focal_mechanisms_arrays(**arrays, **params)
        results["focal_mechanisms"] = mechanism_rows(inputs, _solutions(out))
        _warn.warn_events(
            MechanismFailedWarning,
            "without a mechanism",
            [_failure(out, i, params) for i in np.flatnonzero(out["status"])],
        )
        _warn_coverage(out, arrays["polarity"])
        _warn_fixed_depths(inputs.events, out["status"] == 0, arrays)
        # (HASH v1.2's misfit is that of another mechanism)
        if not DEFAULTS.value("legacy_hash_v12", legacy_hash_v12):
            _warn_ratio_misfit(out, DEFAULTS.value("sp_noise", sp_noise))
        _warn.warn_events(
            DepthClampedWarning,
            "with trial depths below the takeoff tables",
            [
                f"{out['event_id'][i]} ({n} trials)"
                for i, n in enumerate(out["n_depth_below_table"])
                if n
            ],
        )
    return T.output_results(catalog, inputs.tables, results)


#: Polarities of one sign at or above this share of an event's make it
#: one-sided (`PolarityCoverageWarning`).
ONE_SIGN_SHARE = 0.9
#: Takeoff angles spanning less than this (degrees) are a narrow ring
#: (`PolarityCoverageWarning`).
NARROW_RING = 15.0


def _warn_coverage(out: dict, polarity: np.ndarray) -> None:
    """
    `PolarityCoverageWarning`s for the events with a mechanism whose used
    polarities are almost all of one sign (`ONE_SIGN_SHARE`), or whose
    rays (unperturbed) span less than `NARROW_RING` degrees of takeoff.
    """
    order = np.argsort(out["used_event"], kind="stable")
    event = out["used_event"][order]
    takeoff = out["used_takeoff"][order]
    sign = polarity[out["used_observation"][order]]
    one_sign, ring = [], []
    for i in np.flatnonzero(out["status"] == 0):
        rows = slice(*np.searchsorted(event, [i, i + 1]))
        p = sign[rows][sign[rows] != 0]
        down = int((p < 0).sum())
        if len(p) and max(down, len(p) - down) >= ONE_SIGN_SHARE * len(p):
            word = "down" if 2 * down > len(p) else "up"
            one_sign.append(
                f"{out['event_id'][i]} ({max(down, len(p) - down)} of {len(p)} {word})"
            )
        angles = takeoff[rows]
        if len(angles) and np.ptp(angles) < NARROW_RING:
            ring.append(
                f"{out['event_id'][i]} ({angles.min():.0f}-{angles.max():.0f} deg)"
            )
    _warn.warn_events(
        PolarityCoverageWarning,
        "with polarities almost all of one sign: they bound the region of "
        "the P axis (all down) or the T axis (all up), not the nodal planes, "
        "and a collapse or explosion is not a double couple",
        one_sign,
    )
    _warn.warn_events(
        PolarityCoverageWarning,
        f"with takeoff angles in a ring narrower than {NARROW_RING:g} deg: the "
        "rays sample one cone of the focal sphere, which constrains the "
        "planes only where they cross it",
        ring,
    )


#: Trial depths that vary by at least this much (m, one standard deviation)
#: show in the grade that a fixed depth can be wrong (`_warn_fixed_depths()`).
FIXED_DEPTH_ERROR = 5000.0
#: A source less than this (m) below the top of a model is at the top
#: (`_warn_fixed_depths()`): depths in km that were read as metres are.
AT_THE_TOP = 100.0


def _warn_fixed_depths(events: pd.DataFrame, solved: np.ndarray, arrays: dict) -> None:
    """
    The `PoorFitWarning` about the events with a mechanism (``solved``)
    whose depth was fixed (`fixed_depths()`), or with takeoff tables
    (``arrays``) is at their top or above, unless the trial depths vary by at
    least `FIXED_DEPTH_ERROR`.
    """
    depth, kind = events["depth"].to_numpy(), events["depth_type"].to_numpy()
    fixed = fixed_depths(depth, kind)
    top, instead = np.zeros(len(events), dtype=bool), "stations, velocity_models and "
    if "tables" in arrays:
        surface = max(float(t.depths[0]) for t in arrays["tables"])
        top, instead = depth < surface + AT_THE_TOP, ""
        solved = solved & (arrays["depth_sigma"] < FIXED_DEPTH_ERROR)
    found = (fixed | top) & solved
    why = np.where(top, "at the top of the model or above", "as many others")
    why = np.where(kind == ASSIGNED, ASSIGNED, why)
    if not found.any():
        return
    named = [
        f"{event} ({z:g} m, {reason})"
        for event, z, reason in zip(
            events["event_id"][found], depth[found], why[found], strict=True
        )
    ]
    _warn.warn(
        PoorFitWarning,
        _warn.warning_message("whose depth is in doubt", named)
        + ". A wrong depth gives wrong mechanisms of good grades. Give depths in m, "
        f"and where they were fixed {instead}their error, {FIXED_DEPTH_ERROR:g} m "
        "or more: the depth_uncertainty of the origins, or "
        f"depth_uncertainty={FIXED_DEPTH_ERROR} where they have none",
    )


def _warn_ratio_misfit(out: dict, sp_noise: float) -> None:
    """
    One `PoorFitWarning` for the events whose S/P ratios misfit the preferred
    mechanism by more than 1.5 times the largest sum that the search allows
    without need, $Q_\\mathrm{tot} + Q_\\mathrm{extra}$ (see
    `focal_mechanisms_arrays()`): right ratios with a scatter of ``sp_noise``
    stay below it, whatever their number.
    """
    events, first = np.unique(out["solution_event"], return_index=True)
    n, misfit = out["n_sp_ratios"][events], out["sp_misfit"][first]
    allowed = np.maximum(n * sp_noise, 2.0) + np.maximum(n * sp_noise / 2, 2.0)
    bad = n * misfit > 1.5 * allowed
    _warn.warn_events(
        PoorFitWarning,
        f"with S/P ratios that misfit their mechanism by far more than sp_noise "
        f"({sp_noise:g}): give linear S/P, not P/S or its logarithm, corrected for "
        "the stations",
        [
            f"{out['event_id'][i]} ({n} ratios off by {m:.2f} in log10 on average)"
            for i, n, m in zip(events[bad], n[bad], misfit[bad], strict=True)
        ],
    )


def _solutions(out: dict) -> pd.DataFrame:
    """The solution columns of `mechanism_rows()` from the binding's output."""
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
