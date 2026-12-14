"""Earthquake locations with the Hypoinverse rewrite."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from aseis._aseis import hypoinverse as _hyp
from aseis.core import tables as T
from aseis.core.checks import as_1d
from aseis.core.params import Defaults
from aseis.core.stations import StationsLike
from aseis.core.velocity import VelocityModel
from aseis.hypoinverse import _catalog
from aseis.hypoinverse._catalog import (
    STATUS,
    PickSkippedWarning,
    layered_model,
    weight_codes,
)

#: A P or S velocity model: ``CrustModel.layered`` (CRH),
#: ``CrustModel.table`` (CRT), ``CrustModel.linear_gradient`` (CRL) or
#: ``CrustModel.gradient_over_halfspace`` (CRV); ``read_crh`` and
#: ``read_crt`` also return them. ``CrustModel.ray`` computes travel times
#: and takeoff angles.
CrustModel = _hyp.CrustModel


def _python_names(settings) -> dict:
    out = dict(settings)
    depths = out.pop("trial_depths")
    out["trial_depth"] = depths[0] if len(depths) == 1 else depths
    if "weight_thresholds" in out:
        out["weight_thresholds"] = tuple(out["weight_thresholds"])
    return out


#: Default values of the parameters left ``None``, from the Rust binding
#: (read-only; ``dict(DEFAULTS)`` is a mutable copy): the location settings
#: of :func:`locate_arrays` and :func:`locate` (those of the aseis
#: reference wrapper's command file), ``vp_vs`` and ``s_offset``, and the
#: catalog settings of :func:`locate`. Weightings are ``(start_iteration,
#: cutoff, factor1, factor2)``.
DEFAULTS = Defaults(_python_names(_hyp.DEFAULTS))

#: The location settings as Hypoinverse 1.41 sets them without commands
#: (``hypoinverse_defaults=True`` of :func:`locate_arrays`).
HYPOINVERSE_DEFAULTS = Defaults(_python_names(_hyp.defaults(hypoinverse=True)))

#: The location settings: the keywords both :func:`locate_arrays` and
#: :func:`locate` take, with the binding's names.
_SETTINGS = (
    "trial_depth",
    "fix_depth",
    "min_stations",
    "reading_error",
    "rms_error_factor",
    "max_iterations",
    "min_adjustment",
    "min_rms_change",
    "dxfix",
    "dzmax",
    "dzair",
    "damp",
    "eigtol",
    "rback",
    "bacfac",
    "dxmax",
    "d2far",
    "distance_weighting",
    "initial_distance_weighting",
    "residual_weighting",
    "keep_weak_events",
    "s_weight",
    "code_weights",
    "min_datum_elevation",
    "legacy_hypoinverse141",
)

#: Keywords of the reference wrapper that this API replaces.
_REPLACED = {
    "commands": (
        "pass the settings as keywords, e.g. commands=['DIS 4 50 1 3'] is "
        "distance_weighting=(4, 50, 1, 3); see aseis.hypoinverse.DEFAULTS"
    ),
    "workdir": "the rewrite runs in memory and writes no files",
    "timeout": "the rewrite runs in memory; there is no program to stop",
}


def _given(values: dict) -> dict:
    """The location settings in ``values`` that are not None."""
    return {k: values[k] for k in _SETTINGS if values[k] is not None}


def _binding(settings: dict) -> dict:
    """Location settings with the binding's names."""
    out = dict(settings)
    if "trial_depth" in out:
        depth = out.pop("trial_depth")
        out["trial_depths"] = (
            [float(depth)] if np.ndim(depth) == 0 else np.asarray(depth, float).tolist()
        )
    return out


def locate_arrays(
    station_latitude,
    station_longitude,
    station_elevation,
    event_offsets,
    pick_station,
    pick_phase,
    pick_time,
    pick_weight_code,
    *,
    p_model: CrustModel,
    s_model: CrustModel | None = None,
    vp_vs: float | None = None,
    s_offset: float | None = None,
    station_p_delay=None,
    station_s_delay=None,
    station_weight=None,
    station_site=None,
    trial_latitude=None,
    trial_longitude=None,
    trial_model_depth=None,
    trial_origin_time=None,
    trial_fix=None,
    trial_depth: float | Sequence[float] | None = None,
    fix_depth: bool | None = None,
    min_stations: int | None = None,
    reading_error: float | None = None,
    rms_error_factor: float | None = None,
    max_iterations: int | None = None,
    min_adjustment: float | None = None,
    min_rms_change: float | None = None,
    dxfix: float | None = None,
    dzmax: float | None = None,
    dzair: float | None = None,
    damp: float | None = None,
    eigtol: float | None = None,
    rback: float | None = None,
    bacfac: float | None = None,
    dxmax: float | None = None,
    d2far: float | None = None,
    distance_weighting: tuple | None = None,
    initial_distance_weighting: tuple | None = None,
    residual_weighting: tuple | None = None,
    keep_weak_events: bool | None = None,
    s_weight: float | None = None,
    code_weights: Sequence[float] | None = None,
    min_datum_elevation: float | None = None,
    legacy_hypoinverse141: bool | None = None,
    hypoinverse_defaults: bool | None = None,
    _debug_input_addresses: bool | None = None,
) -> dict[str, np.ndarray]:
    """
    Locate many events from arrays.

    Stations are rows of the ``station_*`` arrays (latitude and longitude
    in degrees, elevation in m above sea level, at most 20 000 m in size;
    P and S delays in s, at most 3600 s in size; weights from 0 to 1;
    ``station_site`` gives rows of one site the same number, so that the
    depth datum counts the site once).
    The picks of event ``i`` are rows ``event_offsets[i]:event_offsets[i +
    1]`` of the ``pick_*`` arrays: ``pick_station`` is a station row,
    ``pick_phase`` 0 (P) or 1 (S), ``pick_time`` an absolute time (e.g.
    epoch seconds) and ``pick_weight_code`` a Hypoinverse weight code 0-9.
    The rows are read as Hypoinverse phase cards: an S directly after a P
    of the same station shares that P's card when it fits the card's
    seconds field (to the centisecond, ``CARD_CENTISECONDS``), and every
    other pick is a card of its own. As Hypoinverse does, cards more than
    6 minutes from the event's reference minute (that of the trial origin
    time, else of its first card) are skipped (``pick_skipped``).
    The optional ``trial_*`` arrays (all or none) have one value per event,
    NaN where not given; ``trial_fix`` is 0 (free), 1 (depth), 2
    (hypocenter, given a trial epicenter) or 3 (hypocenter and origin time,
    given both); otherwise 2 and 3 fix only the depth. Without a trial the
    location starts below the station of the earliest weighted P, 2 s
    before it. ``trial_model_depth`` and ``trial_depth`` are model depths
    in km: below the model top for layered and table models, below sea
    level for gradient models.

    S travel times come from ``s_model``, or from the P model times
    ``vp_vs`` plus ``s_offset`` (s; see :data:`DEFAULTS`). Arrays of
    the right dtype (float64, int64) are used without copying, and the
    models are shared, not copied.

    Location settings (``None`` takes the value of :data:`DEFAULTS`, or of
    :data:`HYPOINVERSE_DEFAULTS` with ``hypoinverse_defaults``; the
    Hypoinverse command each mirrors is in brackets):

    - ``trial_depth``: trial depth or depths (km, model depth) of events
      without their own; with several, each free-depth event is located
      from each and the best result kept [ZTR].
    - ``fix_depth``: hold every depth fixed at its trial depth [ZTR].
    - ``min_stations``: fewest weighted readings for a location [MIN].
    - ``reading_error`` (s) and ``rms_error_factor``: the error estimate
      uses ``reading_error**2 + rms_error_factor * rms**2`` [ERR, ERC].
    - ``max_iterations``, ``min_adjustment`` (km) and ``min_rms_change``
      (s): iteration limit and convergence tests [CON].
    - ``dxfix``, ``dzmax``, ``dzair``, ``damp``, ``eigtol``, ``rback``,
      ``bacfac``, ``dxmax``, ``d2far``: damping and step limits [DAM].
    - ``distance_weighting``, ``initial_distance_weighting`` and
      ``residual_weighting``: ``(start_iteration, cutoff, factor1,
      factor2)`` [DIS, DI1, RMS].
    - ``keep_weak_events``: locate events left with fewer than 4 weighted
      readings without distance and residual weighting [JUN].
    - ``s_weight``: weight factor of S readings [SWT];
      ``code_weights``: weights of codes 0-3 [WET].
    - ``min_datum_elevation`` (m): lowest station elevation used for the
      depth datum.
    - ``legacy_hypoinverse141``: reproduce Hypoinverse 1.41's precision
      accidents and bugs (see the crate's PORTING.md).

    Returns a dict of columns. Per event: status (see :data:`STATUS`),
    invalid_pick (row of the first invalid pick, -1 for an invalid trial
    or none), origin_time (s, on the time scale of the picks), latitude
    and longitude (degrees), depth (km below sea level), model_depth (km,
    as the trial depths), depth_datum (m above sea level), datum_stations,
    rms (s), erh and erz (km), error_axis_length (km), error_axis_azimuth
    (degrees clockwise from north) and error_axis_dip (degrees down), each
    (n, 3), covariance (n, 4, 4; origin time in s, north, east and depth
    down in km), singular_values (n, 4), n_weighted, n_s_weighted,
    n_valid, gap (degrees), min_distance (km), iterations, n_free, remark
    (``" "``, ``"#"``, ``"-"``, ``"X"`` or ``"O"``) and quality (``"A"``
    to ``"D"``, blank when not located) as pandas ``str`` arrays (the
    binding's pyarrow ``large_string``, wrapped without a copy), stopped_far
    (iterations stopped because the second closest station was beyond
    ``d2far``) and trial_depth (km, model depth). Per pick, in input
    order: pick_skipped, pick_residual (s), pick_weight, pick_distance
    (km), pick_azimuth (degrees clockwise from north, station seen from
    the epicenter), pick_takeoff (degrees from the downward vertical),
    pick_travel_time (s), pick_delay (s) and pick_importance.
    """
    settings = _binding(_given(locals()))
    f, i = np.float64, np.int64
    options = {
        "vp_vs": vp_vs,
        "s_offset": s_offset,
        "hypoinverse_defaults": hypoinverse_defaults,
        "_debug_input_addresses": _debug_input_addresses,
    }
    out = _hyp.locate(
        as_1d(station_latitude, f, "station_latitude"),
        as_1d(station_longitude, f, "station_longitude"),
        as_1d(station_elevation, f, "station_elevation"),
        as_1d(event_offsets, i, "event_offsets"),
        as_1d(pick_station, i, "pick_station"),
        as_1d(pick_phase, i, "pick_phase"),
        as_1d(pick_time, f, "pick_time"),
        as_1d(pick_weight_code, i, "pick_weight_code"),
        p_model=p_model,
        s_model=s_model,
        station_p_delay=as_1d(station_p_delay, f, "station_p_delay"),
        station_s_delay=as_1d(station_s_delay, f, "station_s_delay"),
        station_weight=as_1d(station_weight, f, "station_weight"),
        station_site=as_1d(station_site, i, "station_site"),
        trial_latitude=as_1d(trial_latitude, f, "trial_latitude"),
        trial_longitude=as_1d(trial_longitude, f, "trial_longitude"),
        trial_model_depth=as_1d(trial_model_depth, f, "trial_model_depth"),
        trial_origin_time=as_1d(trial_origin_time, f, "trial_origin_time"),
        trial_fix=as_1d(trial_fix, i, "trial_fix"),
        **{k: v for k, v in options.items() if v is not None},
        **settings,
    )
    for key in ("remark", "quality"):
        out[key] = pd.array(out[key], dtype="str")
    return out


def _models(velocity_model, s_velocity_model, vp_vs, s_offset, has_s: bool):
    """The P model and the S model keywords of ``locate_arrays``."""
    if isinstance(velocity_model, tuple) and len(velocity_model) == 2:
        velocity_model = velocity_model[1]  # (name, model) from read_crh
    if isinstance(velocity_model, VelocityModel):
        if s_velocity_model is not None or vp_vs is not None or s_offset is not None:
            raise ValueError(
                "a layered VelocityModel has its own S velocities; s_velocity_model, "
                "vp_vs and s_offset apply to CrustModel models"
            )
        p = layered_model(velocity_model, "P")
        # Built only when needed, so a model without usable S velocities
        # still locates P-only catalogs.
        return p, {"s_model": layered_model(velocity_model, "S")} if has_s else {}
    if not isinstance(velocity_model, CrustModel):
        raise TypeError(
            "velocity_model must be an aseis.core VelocityModel, an "
            f"aseis.hypoinverse.CrustModel or a read_crh result, not "
            f"{type(velocity_model).__name__}"
        )
    s = {"s_model": s_velocity_model, "vp_vs": vp_vs, "s_offset": s_offset}
    return velocity_model, {k: v for k, v in s.items() if v is not None}


def locate(
    catalog,
    stations: StationsLike,
    velocity_model: VelocityModel | CrustModel,
    *,
    s_velocity_model: CrustModel | None = None,
    vp_vs: float | None = None,
    s_offset: float | None = None,
    use_catalog_trial: bool | None = None,
    weight_thresholds: Sequence[float] | None = None,
    trial_depth: float | Sequence[float] | None = None,
    fix_depth: bool | None = None,
    min_stations: int | None = None,
    reading_error: float | None = None,
    rms_error_factor: float | None = None,
    max_iterations: int | None = None,
    min_adjustment: float | None = None,
    min_rms_change: float | None = None,
    dxfix: float | None = None,
    dzmax: float | None = None,
    dzair: float | None = None,
    damp: float | None = None,
    eigtol: float | None = None,
    rback: float | None = None,
    bacfac: float | None = None,
    dxmax: float | None = None,
    d2far: float | None = None,
    distance_weighting: tuple | None = None,
    initial_distance_weighting: tuple | None = None,
    residual_weighting: tuple | None = None,
    keep_weak_events: bool | None = None,
    s_weight: float | None = None,
    code_weights: Sequence[float] | None = None,
    min_datum_elevation: float | None = None,
    legacy_hypoinverse141: bool | None = None,
    output: str | None = None,
    inplace: bool = False,
    **replaced,
):
    """
    Locate the events of a catalog with the Hypoinverse rewrite.

    The catalog settings are those of :func:`aseis.reference.hypoinverse.locate`,
    which runs the original program on the same inputs.

    Parameters
    ----------
    catalog
        An ObsPy or obsplus pydantic ``Catalog`` (or ``Event``) or event
        tables (:class:`aseis.core.tables.EventTables`, or a mapping of
        table names to DataFrames) with P and S picks (by phase hint, else
        by the phase of the reference origin's arrival that uses the
        pick). Picks on channels without coordinates or without a time,
        and second P or S picks of a channel, are left out with a warning.
    stations
        Inventory or DataFrame with the coordinates of the picked channels
        (by channel, else the station's first channel).
    velocity_model
        A layered :class:`aseis.core.velocity.VelocityModel`, whose top is
        the station datum (stations are placed on the model surface) and
        whose S velocities give S travel times; or a :data:`CrustModel`
        (CRH, CRT, CRL or CRV, or the ``(name, model)`` of ``read_crh``)
        for P, with S from ``s_velocity_model`` or ``vp_vs`` and
        ``s_offset`` (s; defaults in :data:`DEFAULTS`).
    use_catalog_trial
        Start from each event's reference origin (preferred, else last;
        default True): its epicenter (a latitude or longitude of exactly 0
        counts as not given, as in Hypoinverse's files), its depth below
        sea level converted to a model depth with the depth datum at that
        epicenter (depths at or above the model top count as not given),
        and its time (else the earliest pick). Otherwise each event starts
        below the station of the earliest weighted P, 2 s before it, at
        ``trial_depth``.
    weight_thresholds
        Pick uncertainties (s) at or below which weight codes 0, 1, 2 and 3
        are assigned (default (0.05, 0.1, 0.2, 0.4)); larger uncertainties,
        infinite ones too, get code 4 (unused). A pick's uncertainty is its
        ``time_errors.uncertainty``; where that is missing (or NaN) and a
        lower uncertainty is given, the mean of the lower and upper
        uncertainties (a missing upper counting as 0); an upper
        uncertainty alone is not used. Picks without uncertainty get full
        weight.
    trial_depth
        Trial depth or depths in km below the model top (default 5), used
        for events without a catalog depth (see ``use_catalog_trial``).
    fix_depth
        Hold each event's depth fixed at its trial depth: the catalog depth
        when used, else ``trial_depth`` (default False).
    min_stations, reading_error, ..., legacy_hypoinverse141
        The location settings of :func:`locate_arrays`; ``None`` takes the
        value of :data:`DEFAULTS`.
    output
        ``"pydantic"``, ``"obspy"`` or ``"tables"``; ``None`` (default)
        returns the kind of ``catalog`` (:func:`aseis.core.tables.check_output`).
    inplace
        Add the origins to the events of ``catalog`` (of the output's kind)
        and return it. Otherwise (default) ``catalog`` is not changed; an
        object output of the input's kind shares every unchanged object
        with ``catalog`` (events that were not located, and the picks and
        other origins of the others), so a full copy is avoided: results
        share unchanged objects with the input; deepcopy to edit them.
        Every output event has its own lists.

    Parameters and models are checked before the catalog is read.

    Each event's picks are read as the phase cards of a Hypoinverse phase
    file: one card per channel with its P and S (an S not within -99.99 to
    999.99 s of its P's minute, to the centisecond, gets a card of its
    own), in the order the channels first appear among the event's picks
    (for event tables, in table row order). The result can depend on that
    order: the six-minute window is anchored on the first card's minute
    (its P's, if it has one) and keeps or skips whole cards, of equally
    early weighted P picks the trial starts below the last, and at equal
    distance the depth datum takes the first channel. The order of picks
    across events does not matter.

    Returns
    -------
    The catalog in which every located event has a new preferred origin
    (depth in m below sea level) with arrivals linked to the picks
    (residual, weight, distance, azimuth and takeoff angle), quality,
    uncertainties and comments with the model depth, depth datum,
    principal errors, remark and quality letter. Picks more than 6 minutes
    from an event's reference minute are skipped as Hypoinverse does (one
    :class:`PickSkippedWarning`). Events that cannot be located, located
    with fewer than ``min_stations`` weighted readings, or whose iterations
    stopped far from the stations (``d2far``) are unchanged, listed in one
    :class:`LocationFailedWarning`. All warnings subclass
    :class:`HypoinverseWarning` and, where one exists, the shared kind of
    :mod:`aseis.core.warnings`. Objects that repeat a resource id within
    an event (e.g. a pick appended twice) are used once, with the shared
    ``DuplicateWarning``; events that the event tables leave out are
    unchanged, with the shared ``EventSkippedWarning``
    (:mod:`aseis.core.tables`).
    """
    for key in replaced:
        if key in _REPLACED:
            raise TypeError(f"locate() does not take {key!r}: {_REPLACED[key]}")
        raise TypeError(f"locate() got an unexpected keyword argument {key!r}")
    output = T.check_output(output, source=catalog, inplace=inplace)
    settings = _given(locals())
    use_catalog_trial = DEFAULTS.value("use_catalog_trial", use_catalog_trial)
    thresholds = DEFAULTS.value("weight_thresholds", weight_thresholds)
    weight_codes(np.zeros(0), thresholds)  # checks the thresholds
    p_model, s_kw = _models(velocity_model, s_velocity_model, vp_vs, s_offset, False)
    # Bad settings and models fail before the catalog is read.
    _check(p_model, s_kw, _binding(settings))
    inputs = _catalog.collect(
        catalog,
        stations,
        weight_thresholds=thresholds,
        use_catalog_trial=use_catalog_trial,
    )
    if (inputs.picks["phase"] == "S").any():
        s_kw = _models(velocity_model, s_velocity_model, vp_vs, s_offset, True)[1]
    if use_catalog_trial:
        _catalog.trial_model_depths(inputs, p_model, **_binding(settings))
    out = locate_arrays(
        **inputs.arrays(),
        **inputs.trials(),
        p_model=p_model,
        station_site=inputs.station_site,
        **s_kw,
        **settings,
    )
    return T.output_results(
        catalog,
        inputs.tables,
        _results(inputs, out),
        output=output,
        inplace=inplace,
    )


def _check(p_model, s_kw: dict, settings: dict) -> None:
    """Raise ValueError for invalid settings or models (no events located)."""
    empty_f, empty_i = np.zeros(0), np.zeros(0, dtype=np.int64)
    _hyp.locate(
        empty_f,
        empty_f,
        empty_f,
        np.zeros(1, dtype=np.int64),
        empty_i,
        empty_i,
        empty_f,
        empty_i,
        p_model=p_model,
        **s_kw,
        **settings,
    )


def _results(inputs: _catalog.Inputs, out: dict) -> dict:
    """
    The origin and arrival rows of the located events, with one warning
    about the picks skipped by the time window and one about the events
    not located.
    """
    status = out["status"]
    failed = {int(e): STATUS[int(status[e])] for e in np.flatnonzero(status != 0)}
    far = np.flatnonzero((status == 0) & out["stopped_far"])
    failed.update({int(e): "stopped far from the stations (d2far)" for e in far})
    located = np.flatnonzero((status == 0) & ~out["stopped_far"])
    picks = inputs.picks
    skipped = out["pick_skipped"]
    _catalog.warn(
        PickSkippedWarning,
        "more than 6 minutes from their event's reference minute left out",
        picks.loc[skipped, "pick_id"].tolist(),
        "pick(s)",
    )
    _catalog.warn_failed(inputs, failed)
    event = picks["event"].to_numpy(dtype=np.int64)
    is_located = np.zeros(len(inputs.events), dtype=bool)
    is_located[located] = True
    rows = is_located[event] & ~skipped
    solutions = {
        "event": located,
        "time": out["origin_time"][located],
        "latitude": out["latitude"][located],
        "longitude": out["longitude"][located],
        "depth": out["depth"][located],
        "model_depth": out["model_depth"][located],
        "datum": out["depth_datum"][located],
        "rms": out["rms"][located],
        "erh": out["erh"][located],
        "erz": out["erz"][located],
        "gap": out["gap"][located],
        "min_distance": out["min_distance"][located],
        "error_azimuth": out["error_axis_azimuth"][located],
        "error_dip": out["error_axis_dip"][located],
        "error_length": out["error_axis_length"][located],
        "remark": out["remark"][located],
        "quality": out["quality"][located],
    }
    readings = {
        "event": event[rows],
        "pick_id": picks["pick_id"].to_numpy(dtype=object)[rows],
        "network": picks["network"].to_numpy(dtype=object)[rows],
        "station": picks["station"].to_numpy(dtype=object)[rows],
        "phase": picks["phase"].to_numpy(dtype=object)[rows],
        "residual": out["pick_residual"][rows],
        "weight": out["pick_weight"][rows],
        "distance": out["pick_distance"][rows],
        "azimuth": out["pick_azimuth"][rows],
        "takeoff": out["pick_takeoff"][rows],
    }
    return _catalog.results(inputs, solutions, readings)
