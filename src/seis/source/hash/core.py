"""Focal mechanisms from P polarities (and S/P ratios) with the HASH rewrite."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from seis._seis import hash as _hash
from seis.core import _warn
from seis.core._checks import as_1d, positive
from seis.core._failed import output_results
from seis.core._params import (
    Defaults,
    check_given,
    check_settings,
    takes_settings,
)
from seis.core.stations import StationsLike, channel_table
from seis.core.velocity import layer_nodes, model_from
from seis.source.hash._catalog import (
    PROGRAM,
    add_rays,
    check_sp_ratios,
    collect,
    mechanism_rows,
    models,
)
from seis.warnings import (
    AdjustedWarning,
    EventSkippedWarning,
    FitFailedWarning,
    PoorFitWarning,
)

#: A 1D velocity model or a file of one.
ModelLike = pd.DataFrame | str | os.PathLike

#: The parameters of the binding that are options of `focal_mechanisms()`.
_OPTIONS = (
    "min_picks",
    "max_azimuthal_gap",
    "max_takeoff_gap",
    "max_station_distance",
    "bad_fraction",
    "depth_uncertainty",
    "n_trials",
    "seed",
)

SETTINGS = Defaults({k: v for k, v in _hash.DEFAULTS.items() if k not in _OPTIONS})
"""
The ``settings`` of `focal_mechanisms()` and their defaults, under HASH's own
names, lengths in m. Give only those that you change. The function's docstring
says what each one does.
"""

#: What the ``status`` codes of the binding mean.
STATUS = {
    0: "mechanism found",
    1: "too few observations",
    2: "azimuthal or takeoff angle gap too large",
    3: "invalid observation, source depth or depth uncertainty",
}

#: The takeoff tables reach at least this far (m).
_REACH = 300_000.0
#: The steps of their depths (m).
_STEP = 2000.0


def takeoff_table(
    model: pd.DataFrame, depth_max: float, distance_max: float
) -> _hash.TakeoffTable:
    """
    The takeoff angles of P in a checked 1D ``model``, for sources from its top,
    where the rays arrive, in whole steps down to ``depth_max`` (m below sea
    level) or just below it, out to ``distance_max`` (m).
    """
    tops = model["depth"].to_numpy()
    top = float(tops[0])
    bottom = max(200e3, float(tops[-1]) + 100e3, float(depth_max) + 100e3)
    # (new arrays: the layers as a piecewise-linear profile)
    depth, vel = layer_nodes(model, bottom, "P")
    return _hash.TakeoffTable(
        np.ascontiguousarray(depth, dtype=np.float64),
        np.ascontiguousarray(vel, dtype=np.float64),
        min_depth=top,
        max_depth=top + math.ceil((depth_max - top) / _STEP) * _STEP,
        depth_spacing=_STEP,
        max_distance=distance_max,
    )


def engine(
    azimuth,
    distance,
    polarity,
    impulsive,
    offsets,
    *,
    takeoff=None,
    azimuth_sigma=None,
    takeoff_sigma=None,
    tables: Sequence[_hash.TakeoffTable] | None = None,
    depth=None,
    depth_sigma=None,
    log_sp_ratio=None,
    random_stream=None,
    **params,
) -> dict[str, np.ndarray]:
    """
    The columns of ``seis._seis.hash.focal_mechanisms``, from arrays of any
    kind: the observations of event ``i`` are ``offsets[i]:offsets[i + 1]``,
    and their rays either ``takeoff`` and the two sigmas, or traced in
    ``tables`` from each event's ``depth``.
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
        log_sp_ratio=as_1d(log_sp_ratio, np.float64, "log_sp_ratio"),
        random_stream=as_1d(random_stream, np.int64, "random_stream"),
        **params,
    )
    for key in ("quality", "solution_quality"):
        out[key] = out[key].view("S1").astype("U1")
    return out


def _checked_settings(settings, traced: bool, ratios: bool, varied: bool) -> dict:
    """The settings given, those that this run doesn't use being errors."""
    if traced:
        settings = check_settings(
            settings, SETTINGS, ("sazi", "sthe"), "a velocity_model"
        )
    else:
        settings = check_settings(
            settings, SETTINGS, ("dep2",), "the rays of the arrivals"
        )
    if not ratios:
        settings = check_settings(settings, SETTINGS, ("qbadfac",), "polarities alone")
    if not varied:
        settings = check_settings(settings, SETTINGS, ("sazi", "sthe"), "n_trials 1")
    for name in ("sazi", "sthe"):
        if name in settings:
            positive(f"settings: {name}", settings[name])
    return settings


def run(
    catalog,
    stations: StationsLike | None,
    velocity_model,
    *,
    sp_ratios: pd.DataFrame | None,
    depth_uncertainty: float | None,
    settings: Mapping | None,
    legacy: bool = False,
    **options,
):
    """`focal_mechanisms()`, with the errors of HASH v1.2 if ``legacy``."""
    check_given(options)
    traced = velocity_model is not None
    if traced and stations is None:
        raise ValueError("stations: needed with a velocity_model")
    if not traced:
        for name, value in (
            ("stations", stations),
            ("depth_uncertainty", depth_uncertainty),
        ):
            if value is not None:
                raise ValueError(
                    f"{name}: has no effect without a velocity_model, as the rays "
                    "are then those of the arrivals"
                )
    varied = options["n_trials"] != 1
    if depth_uncertainty is not None:
        positive("depth_uncertainty", depth_uncertainty)
        if not varied:
            raise ValueError(
                "depth_uncertainty: has no effect with n_trials 1, whose one trial "
                "takes the depths as they are"
            )
    settings = _checked_settings(settings, traced, sp_ratios is not None, varied)
    model_list = models(velocity_model) if traced else []
    check_sp_ratios(sp_ratios)
    known = SETTINGS | settings
    sazi, sthe, dep2 = (known.pop(k) for k in ("sazi", "sthe", "dep2"))
    params = {
        **options,
        **known,
        "use_sp_ratios": sp_ratios is not None,
        "legacy_hash_v12": legacy,
    }
    _hash.check_params(**params)
    top = max((float(m["depth"].iloc[0]) for m in model_list), default=-math.inf)
    if not top < dep2 < math.inf:
        raise ValueError(
            "settings: dep2 must be a depth (m) below the top of the velocity_model, "
            f"got {dep2:g}"
        )
    farthest = options["max_station_distance"]
    inputs = collect(
        catalog,
        None if stations is None else channel_table(stations),
        traced,
        sp_ratios=sp_ratios,
        takeoff_uncertainty=sthe,
        depth_uncertainty=depth_uncertainty,
        max_station_distance=farthest,
        bottom=dep2 if traced else None,
    )
    _warn.warn_events(
        EventSkippedWarning,
        "left out",
        [f"{e} ({w})" for e, w in inputs.skipped.items()],
    )
    ev, obs = inputs.events, inputs.observations
    if not len(ev):
        return output_results(
            catalog, inputs.tables, {}, PROGRAM, _NOTE, inputs.skipped
        )
    tables: list[_hash.TakeoffTable] = []
    rays: dict[str, Any]
    if traced:
        # The rays arrive at the stations, in HASH at the first depth of the model.
        if not legacy and not math.isnan(inputs.height):
            model_list = [model_from(m, 0.0 - inputs.height) for m in model_list]
        if farthest == math.inf:
            farthest = float(obs["distance"].max())
        reach = max(_REACH, farthest)
        tables = [takeoff_table(m, dep2, reach) for m in model_list]
        rays = dict(tables=tables, depth=ev["depth"], depth_sigma=ev["depth_error"])
    else:
        rays = dict(
            takeoff=obs["takeoff"],
            azimuth_sigma=np.full(len(obs), float(sazi)),
            takeoff_sigma=obs["takeoff_sigma"],
        )
    out = engine(
        obs["azimuth"],
        obs["distance"],
        obs["polarity"],
        obs["impulsive"],
        inputs.offsets,
        log_sp_ratio=obs["log_sp"],
        random_stream=ev["random_stream"],
        **rays,
        **params,
    )
    ids = ev["event_id"].to_numpy(dtype=object)
    failed = {ids[i]: _failure(out, i, options) for i in np.flatnonzero(out["status"])}
    if len(failed) == len(ids):
        _warn.warn_events(
            FitFailedWarning,
            "without a mechanism, and none with one",
            [f"{e} ({w})" for e, w in failed.items()],
        )
    # (HASH v1.2's misfit is that of another mechanism)
    if not legacy:
        _warn_ratio_misfit(out, ids, known["qbadfac"])
    top = max((float(t.depths[0]) for t in tables), default=-math.inf)
    moved = [
        f"{e} ({n} trials below)" if n else f"{e} (above)"
        for e, n, depth in zip(
            ids, out["n_depth_below_table"], ev["depth"], strict=True
        )
        if n or depth < top
    ]
    _warn.warn_events(
        AdjustedWarning, "with depths moved to the end of the takeoff tables", moved
    )
    ring, fixed = _ring_notes(out), _depth_notes(ev)
    notes = [a + b for a, b in zip(ring, fixed, strict=True)]
    rows = mechanism_rows(inputs, _solutions(out), notes)
    results = {"focal_mechanisms": rows}
    failed = inputs.skipped | failed
    result = output_results(catalog, inputs.tables, results, PROGRAM, _NOTE, failed)
    return add_rays(result, inputs, out) if traced else result


#: How the comment of an event without a mechanism begins.
_NOTE = "HASH: no mechanism in this run"


def _failure(out: dict, i, options: dict) -> str:
    """The grade of event ``i``, which has no mechanism, and why; for a gap, the
    gaps and their limits."""
    code = int(out["status"][i])
    text = f"{out['quality'][i]}: {STATUS[code]}"
    if code == 1:
        n, limit = out["n_polarities"][i] + out["n_sp_ratios"][i], options["min_picks"]
        text += f", {n} of min_picks {limit}" if n else ", none"
        text += f" within max_station_distance={options['max_station_distance']:g} m"
    elif code == 2:
        text += (
            f"; azimuthal gap {out['azimuthal_gap'][i]:.4g} deg "
            f"(max_azimuthal_gap {options['max_azimuthal_gap']:g}), "
            f"takeoff gap {out['takeoff_gap'][i]:.4g} deg "
            f"(max_takeoff_gap {options['max_takeoff_gap']:g})"
        )
    return text


@takes_settings(SETTINGS)
def focal_mechanisms(
    catalog,
    stations: StationsLike | None = None,
    velocity_model: ModelLike | Sequence[ModelLike] | None = None,
    *,
    sp_ratios: pd.DataFrame | None = None,
    min_picks: int = 8,
    max_azimuthal_gap: float = 90.0,
    max_takeoff_gap: float = 60.0,
    max_station_distance: float = 120_000.0,
    bad_fraction: float = 0.1,
    depth_uncertainty: float | None = None,
    n_trials: int = 30,
    seed: int = 0,
    settings: Mapping | None = None,
):
    """
    Find the focal mechanisms of located events from P polarities.

    HASH (Hardebeck & Shearer, 2002, 2003) tries every double couple on a grid,
    keeps those that fit the polarities (and S/P ratios) for rays that vary
    within their errors, and gives their average, with a grade.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Located events whose P picks have a ``polarity``: anything
        `seis.core.to_tables()` reads.
    stations : path, Inventory or pandas.DataFrame, optional
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m). Needed with a
        ``velocity_model``.
    velocity_model : pandas.DataFrame, str, PathLike or a list of them, optional
        A 1D model (`seis.core.velocity.layered_model()`) to trace the rays in,
        or the path of a file of one. It is cut at the mean elevation of the
        stations used, or its top layer extended up to it. Of several, the trials
        take one each in turn: the first trial the first, the second the third and
        so on. Without one, the takeoff angles and azimuths of the arrivals count.
    sp_ratios : pandas.DataFrame, optional
        S/P amplitude ratios: ``event_id``, ``network``, ``station`` and
        ``sp_ratio``, S/P as observed (not its logarithm, nor divided by the cube
        of vp/vs), corrected for the station (``location`` and ``channel`` make no
        difference). Emergent polarities of an event with ratios are not used.
    min_picks : int, default 8
        Fewest polarities and S/P ratios, together, of an event.
    max_azimuthal_gap : float, default 90.0
        Largest gap (degrees) between the azimuths of an event's rays.
    max_takeoff_gap : float, default 60.0
        Largest gap (degrees) between their takeoff angles.
    max_station_distance : float, default 120000.0
        Farthest station (m) that counts; ``inf`` for no limit.
    bad_fraction : float, default 0.1
        The share of the polarities that may be wrong.
    depth_uncertainty : float, optional
        Standard deviation (m) by which the trials vary the depth of every
        event. Without it that of its origin, or 1000 m where it has none.
    n_trials : int, default 30
        Number of trials; the first takes the rays as they are.
    seed : int, default 0
        Seed of the random numbers.
    settings : dict, optional
        HASH's other parameters by its own names, only those you change, such as
        ``{"dang": 2.0}``:

        - ``dang``, default 5: Spacing (°) of the grid of mechanisms, at least 1.
        - ``nmax0``, default 500: Where more mechanisms than this fit the data, this
          many of them, drawn at random, are averaged.
        - ``cangle``, default 45: Mechanisms within this angle (°) of a solution
          belong to it.
        - ``prob_max``, default 0.1: A smallest value, despite its name: an event
          gets a second or further solution only if that one's probability is at
          least this.
        - ``qbadfac``, default 0.3: Noise of the S/P ratios (log10; 0.3 is a factor
          of 2). With ``sp_ratios``.
        - ``sazi``, default 5: Standard deviation (°) of the azimuths, for all
          arrivals. Without a ``velocity_model``.
        - ``sthe``, default None: Standard deviation (°) of the takeoff angles, for
          all arrivals; without it each arrival's own, else 10. Without a
          ``velocity_model``.
        - ``dep2``, default 100000: Depth (m below sea level) that the tables of
          takeoff angles reach, in steps of 2000 m. Events below it are left out.
          With a ``velocity_model``.

    Returns
    -------
    Catalog or EventTables
        The catalog, of the kind given, with the mechanisms: the planes, the P, T
        and N axes, the ``quality`` (A to D), ``probability`` and ``misfit``.
        HASH's first solution of an event, not always the likeliest, is its
        preferred one. An event without a mechanism has a comment that says why.
        With a ``velocity_model``, the arrivals of the event's preferred (else last)
        origin that have no ``azimuth`` or ``takeoff_angle`` (degrees) get that of
        the ray that HASH used, of its first trial: the ray in the first model from
        the depth of the origin. Rays already in the catalog stay, so they can
        differ from HASH's. No arrivals are added.

    Examples
    --------
    ```python
    import seis.locate.hypoinverse as hypo
    import seis.source.hash as hash
    from seis import examples

    ex = examples.load()  # one mechanism: strike 30, dip 60, rake 90
    located = hypo.locate(ex.catalog, ex.inventory, ex.model).catalog
    mechanisms = hash.focal_mechanisms(located, ex.inventory, ex.model)
    ```

    More in the [HASH guide](../user-guide/hash.qmd).
    """
    return run(
        catalog,
        stations,
        velocity_model,
        sp_ratios=sp_ratios,
        depth_uncertainty=depth_uncertainty,
        settings=settings,
        min_picks=min_picks,
        max_azimuthal_gap=max_azimuthal_gap,
        max_takeoff_gap=max_takeoff_gap,
        max_station_distance=max_station_distance,
        bad_fraction=bad_fraction,
        n_trials=n_trials,
        seed=seed,
    )


#: Rays that span less than this (degrees) are a narrow ring.
NARROW_RING = 15.0


def _ring_notes(out: dict) -> list[str]:
    """For the comment of each event: that its rays (unperturbed) are a narrow
    ring. A ray and its opposite see the same of a mechanism, so the angles are
    those from the vertical, up or down."""
    angles = pd.Series(90.0 - np.abs(out["used_takeoff"] - 90.0))
    ends = angles.groupby(out["used_event"]).agg(["min", "max"])
    notes = [""] * len(out["status"])
    for event, low, high in ends.itertuples():
        if high - low < NARROW_RING:
            notes[event] = (
                f"; the rays leave in a ring from {low:.0f} to {high:.0f} deg from "
                "the vertical, which constrains the planes only where they cross it"
            )
    return notes


def _depth_notes(events: pd.DataFrame) -> list[str]:
    """For the comment of each event: that the catalog marks its depth as
    fixed."""
    note = (
        "; the depth was fixed (operator assigned), and a wrong one gives a wrong "
        "mechanism of a good grade"
    )
    return [note if t == "operator assigned" else "" for t in events["depth_type"]]


def _warn_ratio_misfit(out: dict, ids: np.ndarray, qbadfac: float) -> None:
    """
    One `PoorFitWarning` for the events whose S/P ratios misfit the preferred
    mechanism by more than 1.5 times the largest sum that the search allows
    without need, $Q_\\mathrm{tot} + Q_\\mathrm{extra}$ (About HASH,
    "Method"): right ratios with a scatter of ``qbadfac``
    stay below it, whatever their number.
    """
    events, first = np.unique(out["solution_event"], return_index=True)
    n, misfit = out["n_sp_ratios"][events], out["sp_misfit"][first]
    allowed = np.maximum(n * qbadfac, 2.0) + np.maximum(n * qbadfac / 2, 2.0)
    bad = n * misfit > 1.5 * allowed
    _warn.warn_events(
        PoorFitWarning,
        f"with S/P ratios that misfit their mechanism by far more than qbadfac "
        f"({qbadfac:g}): give S/P as observed, not divided by (vp/vs)^3, not P/S and "
        "no logarithm, corrected for the stations",
        [
            f"{ids[i]} ({n} ratios off by {m:.2f} in log10 on average)"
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
