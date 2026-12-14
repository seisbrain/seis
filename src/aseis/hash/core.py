"""Focal mechanisms from P polarities (and S/P ratios) with the HASH rewrite."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from aseis._aseis import hash as _hash
from aseis.core import tables as T
from aseis.core.checks import as_1d
from aseis.core.params import Defaults
from aseis.core.stations import StationsLike
from aseis.core.velocity import VelocityModel
from aseis.hash._catalog import (
    DepthClampedWarning,
    EventSkippedWarning,
    MechanismFailedWarning,
    check_sp_ratios,
    collect,
    mechanism_rows,
    models,
    warn,
)

#: Takeoff angle table of a 1D velocity model (``aseis._aseis.hash``).
TakeoffTable = _hash.TakeoffTable

#: Defaults of the parameters left ``None``, from the Rust binding, shared
#: by the functions of this module: each takes the ones it has. The search
#: parameters are those of :func:`focal_mechanisms_from_arrays` (including
#: ``max_output``, which :func:`focal_mechanisms` does not take: it asks for
#: no acceptable mechanisms) and, except ``max_output`` and
#: ``use_sp_ratios``, of :func:`focal_mechanisms`; ``azimuth_uncertainty``,
#: ``takeoff_uncertainty`` and ``depth_uncertainty`` only of
#: :func:`focal_mechanisms`; the ``table_*`` ones of :func:`takeoff_table`;
#: ``max_events`` and ``max_output_rows`` are limits of a call.
DEFAULTS = Defaults(_hash.DEFAULTS)

#: Meaning of the ``failure`` codes of :func:`focal_mechanisms_from_arrays`
#: (0: a mechanism was found). The quality letter (E for code 2, F for the
#: others) is in the ``quality`` column.
FAILURES = {
    1: "too few observations",
    2: "azimuthal or takeoff angle gap too large",
    3: "no acceptable mechanism",
    4: "invalid observation, source depth or depth uncertainty",
}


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
    model: VelocityModel,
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
    depths run from there to ``max_depth`` in ``depth_step`` steps.
    Distances run from 0 to ``max_distance`` km in ``distance_step`` steps.
    ``None`` takes the ``table_*`` values of :data:`DEFAULTS` (100 km,
    300 km, 2 km, 2 km and 9000 rays). The table's ``angles`` and
    ``takeoff()`` are in degrees from the downward vertical (QuakeML), NaN
    where no ray arrives.
    """
    deepest = DEFAULTS["table_max_depth"] if max_depth is None else max_depth
    bottom = max(200.0, float(model.depth[-1]) + 100.0, float(deepest) + 100.0)
    depth, vel = model.nodes(bottom, "P")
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
        min_depth=float(model.depth[0]),
        **{k: v for k, v in grid.items() if v is not None},
    )


def focal_mechanisms_from_arrays(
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

    Observations of event ``i`` are ``offsets[i]:offsets[i + 1]``, with
    ``azimuth`` (degrees clockwise from north) and epicentral ``distance``
    (km). ``polarity`` is +1 (up), -1 (down) or 0 for an S/P ratio, whose
    log10 value is read from ``sp_ratio``; ``impulsive`` marks impulsive
    onsets (emergent ones get half the weight). Rays come either from
    ``takeoff`` (degrees from the downward vertical, QuakeML) perturbed in
    every trial but the first by Gaussian errors of ``azimuth_sigma`` and
    ``takeoff_sigma`` (degrees), or from ``tables`` (see
    :func:`takeoff_table`) at each event's ``depth`` (km below sea level)
    perturbed in every trial but the first by ``depth_sigma`` (km; 0 or
    less means 1 km, as in HASH), cycling through the tables. ``stream``
    gives each event's random stream (default: its index), so that an event
    with the same stream gets the same result in any batch. Arrays of the
    right dtype (float64, int64, bool) are used without copying.

    Parameters, ``None`` taking the value of :data:`DEFAULTS`:

    min_observations (8)
        Fewer usable observations (polarities, plus S/P ratios with
        ``use_sp_ratios``) give failure 1.
    max_azimuthal_gap, max_takeoff_gap (90, 60)
        Larger gaps (degrees) give failure 2.
    grid_spacing (5)
        Spacing (degrees) of the grid of trial mechanisms.
    n_trials (30)
        Monte-Carlo trials of the rays; the first is unperturbed, so 1
        gives a deterministic result.
    max_mechanisms (500)
        Acceptable mechanisms over all trials used for the preferred
        mechanism (a random subset when there are more).
    max_output (500)
        Acceptable mechanisms returned per event.
    bad_fraction (0.1)
        Assumed fraction of wrong polarities.
    max_distance (120)
        Observations farther than this (km) are not used.
    cutoff_angle (45)
        Angle (degrees) defining a "close" mechanism for the probability.
    min_multiple_probability (0.1)
        Probability above which further solutions are returned.
    use_sp_ratios (False)
        Use S/P ratios (and only impulsive polarities) as HASH's driver 3.
    sp_noise (0.3)
        Assumed noise of log10 S/P ratios.
    seed (0)
        Seed of the random perturbations.
    legacy_hash_v12 (False)
        Reproduce HASH v1.2's integer-truncated gaps, its misfit and station
        distribution ratio weights (from a mechanism whose angles are read
        as radians) and its probability truncation. Without it the misfits,
        station distribution ratios and so the A to D grades differ from
        HASH v1.2 output (see the crate's PORTING.md); set it to compare
        with HASH v1.2 catalogs.

    Returns a dict of columns: per event (failure, see :data:`FAILURES`,
    quality, n_polarities, n_sp_ratios, azimuthal_gap, takeoff_gap,
    n_acceptable, n_depth_above_table, n_depth_below_table,
    invalid_observation), per solution (solution_event, strike, dip, rake,
    fault_plane_uncertainty, aux_plane_uncertainty, probability,
    misfit_fraction, sp_misfit, station_distribution_ratio,
    solution_quality), per acceptable mechanism (acceptable_event,
    acceptable_strike, acceptable_dip, acceptable_rake) and per used
    observation (used_event, used_observation, used_azimuth, used_takeoff,
    the latter from the downward vertical). Quality columns hold
    one-character strings (A to D, E or F).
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
        min_observations=min_observations,
        max_azimuthal_gap=max_azimuthal_gap,
        max_takeoff_gap=max_takeoff_gap,
        grid_spacing=grid_spacing,
        n_trials=n_trials,
        max_mechanisms=max_mechanisms,
        max_output=max_output,
        bad_fraction=bad_fraction,
        max_distance=max_distance,
        cutoff_angle=cutoff_angle,
        min_multiple_probability=min_multiple_probability,
        use_sp_ratios=use_sp_ratios,
        sp_noise=sp_noise,
        seed=seed,
        legacy_hash_v12=legacy_hash_v12,
        _debug_input_addresses=_debug_input_addresses,
    )
    for key in ("quality", "solution_quality"):
        out[key] = out[key].view("S1").astype("U1")
    return out


def focal_mechanisms(
    catalog,
    stations: StationsLike | None = None,
    velocity_models: VelocityModel | Sequence[VelocityModel] | None = None,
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
):
    """
    Compute focal mechanisms of a catalog with HASH (Hardebeck & Shearer).

    ``catalog`` is an ObsPy or obsplus pydantic ``Catalog`` (or ``Event``)
    or event tables (:class:`aseis.core.tables.EventTables`, or a mapping
    of table names to DataFrames). Each event's reference origin
    (preferred, else last) and its P picks with a positive or negative
    polarity are used; impulsive onsets weigh twice as much as emergent
    ones; a pick without an ``onset`` counts as emergent (so it weighs half,
    and is not used with ``sp_ratios``). Picks of other phases, without a
    polarity or undecidable are not used. Rays come from one of two sources:

    * ``velocity_models`` given: takeoff angles are computed in these 1D
      models (see :func:`takeoff_table`; cycled through the trials) while
      the source depth is perturbed by its uncertainty, and azimuths and
      distances come from ``stations`` (by channel, else the station's
      first channel; polarities and S/P ratios at stations without
      coordinates are not used, with a :class:`MissingStationWarning`). This is
      HASH's own approach (hash_driver2). Depths are in metres below sea
      level, as in QuakeML, and the models' depths in km below sea level.
    * otherwise: the azimuth, takeoff angle (and its uncertainty, else
      ``takeoff_uncertainty``) and distance of the origin's arrival for each
      pick are used (as written by Hypoinverse or NonLinLoc), perturbed by
      ``azimuth_uncertainty`` and the takeoff angle uncertainty
      (hash_driver1). An arrival without a distance counts as 0 km, so
      ``max_distance`` never leaves it out. A pick without a usable arrival
      takes the ray of another P arrival at the same station, and is not
      used if there is none (nor is an S/P ratio at such a station), with a
      :class:`MissingRayWarning`.

    The first trial uses the unperturbed rays (or depth).

    Events are skipped, with an :class:`EventSkippedWarning`, when their
    origin lacks a latitude, longitude or depth, or (with velocity models)
    when the source is below the takeoff tables (``max_depth``). Events for
    which HASH finds no mechanism (too few observations, large gaps or no
    acceptable mechanism) get a :class:`MechanismFailedWarning`; events
    whose perturbed depths went below the tables, which clamps them as in
    HASH, a :class:`DepthClampedWarning`. Each kind is one warning per call
    listing the event ids; all subclass :class:`HashWarning`, and the
    skipped and clamped kinds also the shared kinds of
    :mod:`aseis.core.warnings`. Rows that
    :func:`aseis.core.tables.to_tables` leaves out (all but the first of
    objects repeating a resource id within an event, times out of range)
    are reported with the shared
    :class:`aseis.core.warnings.DuplicateWarning` and
    :class:`aseis.core.warnings.TimeOutOfRangeWarning`, which are not
    :class:`HashWarning`. Depths above the model's surface
    are clamped to it without a warning.

    Parameters
    ----------
    sp_ratios
        Optional S/P amplitude ratios (linear, corrected for site effects)
        with columns event_id (the event's resource id), network, station,
        sp_ratio. When given, mechanisms are found from polarities and
        ratios together (hash_driver3) and only impulsive polarities are
        used. Ratios that are not positive numbers, and ratios of no event
        in the catalog, are left out with a :class:`RatioSkippedWarning`
        (one for each kind).
    min_observations, max_azimuthal_gap, max_takeoff_gap, grid_spacing,
    n_trials, max_mechanisms, bad_fraction, max_distance, cutoff_angle,
    min_multiple_probability, sp_noise, seed, legacy_hash_v12
        As in :func:`focal_mechanisms_from_arrays`; ``None`` takes the
        value of :data:`DEFAULTS`. Without ``legacy_hash_v12`` the misfits,
        station distribution ratios and grades differ from HASH v1.2's.
    azimuth_uncertainty, takeoff_uncertainty
        Standard deviations (degrees) of the ray perturbations without
        velocity models (default 5 and 10); an arrival's own takeoff angle
        uncertainty takes precedence.
    depth_uncertainty
        Standard deviation (km) of the source depth perturbations (with
        velocity models only) for origins without a depth uncertainty or
        with 0 (their own, in metres, takes precedence). ``None`` takes the
        value of :data:`DEFAULTS` (1 km); 0 or less also means 1 km, as in
        HASH.
    max_depth
        Deepest source (km below sea level) of the takeoff tables (default
        100 km); deeper events are skipped.
    output
        ``"pydantic"``, ``"obspy"`` or ``"tables"``; ``None`` (default)
        returns the kind of ``catalog`` (:func:`aseis.core.tables.check_output`).
    inplace
        Add the mechanisms to the events of ``catalog`` (of the output's
        kind) and return it. Otherwise (default) ``catalog`` is not
        changed. Results share unchanged objects with the input; deepcopy
        to edit them: an object output of the input's kind has a shallow
        copy of every event, with its own lists, holding the same picks,
        origins and other objects as ``catalog``, so a full copy of the
        catalog is avoided.

    Each event draws its random numbers from a stream derived from its
    resource id, so its result does not depend on the other events in the
    catalog or their order.

    Parameters are checked before the catalog is read.

    Returns
    -------
    The catalog with HASH focal mechanisms added: each event's solutions
    (the most likely one and its multiples), the most likely one as its
    preferred focal mechanism. Nodal plane 1 is the solution and plane 2
    its auxiliary plane; the mechanism holds the azimuthal gap, the
    polarity count, the misfit fraction and the station distribution ratio.
    Its comment holds the rest, as text: ``"HASH quality <A-D>; probability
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
    params = DEFAULTS.given(
        min_observations=min_observations,
        max_azimuthal_gap=max_azimuthal_gap,
        max_takeoff_gap=max_takeoff_gap,
        grid_spacing=grid_spacing,
        n_trials=n_trials,
        max_mechanisms=max_mechanisms,
        max_output=0,
        bad_fraction=bad_fraction,
        max_distance=max_distance,
        cutoff_angle=cutoff_angle,
        min_multiple_probability=min_multiple_probability,
        use_sp_ratios=sp_ratios is not None,
        sp_noise=sp_noise,
        seed=seed,
        legacy_hash_v12=legacy_hash_v12,
    )
    azimuth_uncertainty = float(
        DEFAULTS.value("azimuth_uncertainty", azimuth_uncertainty)
    )
    takeoff_uncertainty = float(
        DEFAULTS.value("takeoff_uncertainty", takeoff_uncertainty)
    )
    # Parameter errors (and bad tables) fail before the catalog is read.
    _check(params)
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
    warn(EventSkippedWarning, "skipped", inputs.skipped)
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
    results = {}
    if len(ev):
        out = focal_mechanisms_from_arrays(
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
        warn(
            MechanismFailedWarning,
            "without a mechanism",
            [
                f"{ids[i]} ({out['quality'][i]}: {FAILURES[int(code)]})"
                for i, code in enumerate(out["failure"])
                if code
            ],
        )
        warn(
            DepthClampedWarning,
            "with trial depths below the takeoff tables",
            [
                f"{ids[i]} ({n} trials)"
                for i, n in enumerate(out["n_depth_below_table"])
                if n
            ],
        )
    return T.output_results(
        catalog, inputs.tables, results, output=output, inplace=inplace
    )


def _check(params: dict) -> None:
    """Raise ValueError for invalid parameters: a call without events."""
    empty = np.zeros(0)
    focal_mechanisms_from_arrays(
        empty,
        empty,
        np.zeros(0, np.int64),
        np.zeros(0, bool),
        np.zeros(1, np.int64),
        takeoff=empty,
        azimuth_sigma=empty,
        takeoff_sigma=empty,
        sp_ratio=empty,
        **params,
    )


def _solutions(out: dict) -> pd.DataFrame:
    """The solution columns of :func:`mechanism_rows` from the binding's output."""
    ev = out["solution_event"]
    n_events = len(out["failure"])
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
