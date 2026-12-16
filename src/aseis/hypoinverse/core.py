"""Earthquake locations with the Hypoinverse rewrite."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import pandas as pd
import xarray as xr

import aseis.io as aio
from aseis._aseis import hypoinverse as _hyp
from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.checks import as_1d
from aseis.core.params import Defaults, reject_unknown
from aseis.core.stations import StationsLike
from aseis.core.velocity import require_1d
from aseis.hypoinverse import _catalog
from aseis.hypoinverse._catalog import (
    STATUS,
    layered_model,
    weight_codes,
)
from aseis.hypoinverse._warnings import (
    PickSkippedWarning,
)

CrustModel = _hyp.CrustModel
"""
A Hypoinverse P or S velocity model.

Built with ``CrustModel.layered`` (CRH), ``CrustModel.table`` (CRT),
``CrustModel.linear_gradient`` (CRL) or ``CrustModel.gradient_over_halfspace``
(CRV); `read_crh()` and `read_crt()` also return them.
``CrustModel.ray`` computes travel times and takeoff angles.
"""


def _python_names(settings) -> dict:
    out = dict(settings)
    depths = out.pop("trial_depths")
    out["trial_depth"] = depths[0] if len(depths) == 1 else depths
    if "weight_thresholds" in out:
        out["weight_thresholds"] = tuple(out["weight_thresholds"])
    return out


DEFAULTS = Defaults(_python_names(_hyp.DEFAULTS))
"""
Default values of the parameters left ``None``.

From the Rust binding (read-only; ``dict(DEFAULTS)`` is a mutable copy):
the location settings of `locate_arrays()` and `locate()` (those
of the aseis reference wrapper's command file), ``vp_vs``{.gd-no-link} and
``s_offset``, and the catalog settings of `locate()`. Weightings are
``(start_iteration, cutoff, factor1, factor2)``.
"""

HYPOINVERSE_DEFAULTS = Defaults(_python_names(_hyp.defaults(hypoinverse=True)))
"""
The location settings as Hypoinverse 1.41 sets them without commands.

They apply with ``hypoinverse_defaults=True`` of `locate_arrays()`.
"""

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
        "pass the settings as keywords, e.g. commands=['DIS 4 50 1 3'] (km) is "
        "distance_weighting=(4, 50000, 1, 3) (m); see aseis.hypoinverse.DEFAULTS"
    ),
    "workdir": "the rewrite runs in memory and writes no files",
    "timeout": "the rewrite runs in memory; there is no program to stop",
}


def _binding(settings: dict) -> dict:
    """Location settings with the binding's names."""
    out = dict(settings)
    if "trial_depth" in out:
        depth = out.pop("trial_depth")
        out["trial_depths"] = (
            [float(depth)] if np.ndim(depth) == 0 else np.asarray(depth, float).tolist()
        )
    return out


def distance_azimuth(
    latitude, longitude, station_latitude, station_longitude
) -> tuple[np.ndarray, np.ndarray]:
    """
    Epicentral distances and azimuths as Hypoinverse computes them.

    Parameters
    ----------
    latitude, longitude : numpy.ndarray of float64
        Epicenters (degrees).
    station_latitude, station_longitude : numpy.ndarray of float64
        Stations (degrees), one per epicenter.

    Returns
    -------
    tuple of numpy.ndarray
        Distances (m) and azimuths (degrees clockwise from north, 0 to
        360) from the epicenters to the stations.
    """
    return _hyp.distance_azimuth(
        latitude, longitude, station_latitude, station_longitude
    )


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
    pick_line=None,
    skipped_event=None,
    skipped_line=None,
    _debug_input_addresses: bool | None = None,
) -> dict[str, np.ndarray]:
    """
    Locate many events from arrays.

    Every setting left ``None`` takes its value from `DEFAULTS` (or
    `HYPOINVERSE_DEFAULTS` with ``hypoinverse_defaults``). The
    Hypoinverse command each setting mirrors is in brackets.

    Parameters
    ----------
    station_latitude, station_longitude : array_like of float
        Station coordinates (degrees), one row per station.
    station_elevation : array_like of float
        Station elevations (m above sea level, at most 20 000 m in size).
    event_offsets : array_like of int
        The picks of event ``i`` are rows ``event_offsets[i]`` to
        ``event_offsets[i + 1]`` of the ``pick_*`` arrays.
    pick_station : array_like of int
        Station row of each pick.
    pick_phase : array_like of int
        0 (P) or 1 (S).
    pick_time : array_like of float
        Absolute arrival times, e.g. epoch seconds.
    pick_weight_code : array_like of int
        Hypoinverse weight codes 0-9; 4 and above are not used.
    p_model : CrustModel
        P velocity model.
    s_model : CrustModel, optional
        S velocity model; otherwise S times are ``vp_vs``{.gd-no-link} times the P times
        plus ``s_offset`` [SAL].
    vp_vs : float, default 1.73
        Ratio of S to P travel times without ``s_model`` [POS].
    s_offset : float, default 0.0
        Added to the S times computed from ``vp_vs``{.gd-no-link} (s) [PSM].
    station_p_delay, station_s_delay : array_like of float, optional
        Station delays (s, at most 3600 s in size).
    station_weight : array_like of float, optional
        Station weights from 0 to 1 (default 1).
    station_site : array_like of int, optional
        Rows with the same number are one site, which the depth datum counts
        once (default: rows with the same coordinates and elevation).
    trial_latitude, trial_longitude : array_like of float, optional
        Trial epicenter of each event (degrees, NaN for none).
    trial_model_depth : array_like of float, optional
        Trial depth of each event (m, model depth, NaN for none).
    trial_origin_time : array_like of float, optional
        Trial origin time of each event (NaN for none).
    trial_fix : array_like of int, optional
        0 free, 1 depth, 2 hypocenter (given an epicenter), 3 hypocenter and
        origin time (given both); 2 and 3 otherwise fix only the depth.
    trial_depth : float or sequence of float, default 5000.0
        Trial depth (m, model depth); with several, the best result is kept
        [ZTR].
    fix_depth : bool, default False
        Hold each depth fixed at its trial depth [ZTR fix flag].
    min_stations : int, default 4
        Fewest weighted readings for a location [MIN].
    reading_error : float, default 0.1
        Assumed reading and timing error (s) [ERR].
    rms_error_factor : float, default 1.0
        Weight of the RMS in the error estimates [ERC].
    max_iterations : int, default 20
        Iterations after which a location stops near its RMS minimum; not a cap [CON].
    min_adjustment : float, default 40.0
        Stop when the hypocentral step is smaller than this (m) [CON].
    min_rms_change : float, default 0.001
        Stop when the RMS changes by less than this (s) [CON].
    dxfix : float, default 7000.0
        Keep the depth fixed until the epicentral step is below this (m)
        [DAM].
    dzmax : float, default 30000.0
        Damp depth steps larger than this (m) [DAM].
    dzair : float, default 0.5
        Fraction of the distance to the model top moved up in place of a step
        into the air [DAM].
    damp : float, default 0.9
        Damping factor of the inversion [DAM].
    eigtol : float, default 0.012
        Smallest singular value used in the inversion [DAM].
    rback : float, default 0.02
        Move back when the RMS increases by more than this (s) [DAM].
    bacfac : float, default 0.6
        Fraction of the last step moved back when the RMS increases [DAM].
    dxmax : float, default 50000.0
        Largest hypocentral step per iteration (m) [DAM].
    d2far : float, default 250000.0
        Stop when the second closest station is farther than this (m) [DAM].
    distance_weighting : tuple, default (4, 50000.0, 1.0, 3.0)
        (start iteration, minimum scale distance in m, taper start and end
        as multiples of the second closest station's distance) [DIS].
    initial_distance_weighting : tuple, default (100, 50000.0, 3.0, 6.0)
        The same, for the iterations before ``distance_weighting`` starts;
        the default start of 100 leaves it off [DI1].
    residual_weighting : tuple, default (4, 0.16, 1.5, 3.0)
        (start iteration, minimum RMS in s, taper start and end as multiples
        of the RMS) [RMS].
    keep_weak_events : bool, default False
        Drop distance and residual weighting when they would leave fewer than
        4 weighted readings [JUN].
    s_weight : float, default 1.0
        Factor applied to all S weights [SWT].
    code_weights : sequence of float, default (1.0, 0.75, 0.5, 0.25)
        Weights of codes 0-3 [WET].
    min_datum_elevation : float, default -120.0
        Lowest station elevation used for the depth datum (m) [GEO].
    legacy_hypoinverse141 : bool, default False
        Reproduce Hypoinverse 1.41's precision accidents and bugs.
    hypoinverse_defaults : bool, default False
        Take the settings left ``None`` from Hypoinverse 1.41's own defaults.
    pick_line, skipped_event, skipped_line : array_like of int, optional
        The line bookkeeping of `read_dataset()`, so that its result
        passes directly; ``pick_line`` must have one value per pick, and the
        location does not use them.

    Returns
    -------
    dict of numpy.ndarray
        Columns per event: status (see `STATUS`), invalid_pick (row
        of the first invalid pick, -1 for an invalid trial or none),
        origin_time (s, on the time scale of the picks), latitude and
        longitude (degrees), depth (m below sea level), model_depth (m,
        as the trial depths), depth_datum (m above sea level),
        datum_stations, rms (s), erh and erz (m), error_axis_length (m),
        error_axis_azimuth (degrees clockwise from north) and
        error_axis_dip (degrees down), each (n, 3), covariance (n, 4, 4;
        origin time in s, north, east and depth down in m),
        singular_values (n, 4; of the derivatives per km, as Hypoinverse
        computes them), n_weighted, n_s_weighted, n_valid, gap
        (degrees), min_distance (m), iterations, n_free, remark (``" "``,
        ``"#"``, ``"-"``, ``"X"`` or ``"O"``, see `REMARKS`) and quality
        (``"A"`` to ``"D"``, blank when not located) as pandas ``str`` arrays,
        stopped_far (iterations stopped because the second closest station
        was beyond ``d2far``) and trial_depth (m, model depth). Per pick,
        in input order: pick_skipped, pick_residual (s), pick_weight,
        pick_distance (m), pick_azimuth (degrees clockwise from north,
        station seen from the epicenter), pick_takeoff (degrees from the
        downward vertical), pick_travel_time (s), pick_delay (s) and
        pick_importance.

    Notes
    -----
    The rows of each event are read as Hypoinverse phase cards: an S
    directly after a P of the same station shares that P's card when it
    fits the card's seconds field (to the centisecond,
    ``CARD_CENTISECONDS``), and every other pick is a card of its own. As
    Hypoinverse does, cards more than 6 minutes from the event's reference
    minute (that of the trial origin time, else of its first card) are
    skipped (``pick_skipped``).

    Iteration stops when the hypocentral step or the RMS change is below
    ``min_adjustment`` or ``min_rms_change`` or, after ``max_iterations``
    iterations, when the RMS is within ``rback`` of its minimum, but not
    before both weighting start iterations (4 by default) have passed.
    ``max_iterations`` is therefore not a hard cap: a guard stops 100
    iterations after it, and events that iterate past it get remark
    ``"#"``. The damping is halved after 3/5 of ``max_iterations``.

    Without a trial, the location starts below the station of the earliest
    weighted P, 2 s before it. Trial depths are model depths: below the
    model top for layered and table models, below sea level for gradient
    models.

    Weights and counts, as Hypoinverse's (``hyloc.for``): ``pick_weight``
    is a reading's final weight (code, station, distance and residual
    weights, scaled to a mean of 1 over the readings the residual
    weighting kept); ``n_weighted`` counts the readings with a final
    weight above 0.1 and ``n_s_weighted`` the S among them; ``gap`` and
    ``min_distance`` use the readings with a weight of at least 0.1;
    ``n_valid`` counts the readings with weight codes 0-3; and ``rms`` is
    ``sqrt(sum((w * r) ** 2) / sum(w ** 2))`` over the ``pick_weight``
    ``w`` and ``pick_residual`` ``r`` of the event's readings.

    Arrays of the right dtype (float64, int64) are used without copying,
    and the models are shared, not copied.
    """
    settings = _binding(DEFAULTS.collect(locals(), _SETTINGS))
    f, i = np.float64, np.int64
    _check_lines(pick_time, pick_line, skipped_event, skipped_line)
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


def _rows(x, dtype, name: str) -> int:
    """The length of a one-dimensional array that is given."""
    a = as_1d(x, dtype, name)
    assert a is not None
    return len(a)


def _check_lines(pick_time, pick_line, skipped_event, skipped_line) -> None:
    """Check the line bookkeeping of a `read_dataset()` result."""
    if pick_line is not None:
        n = _rows(pick_time, np.float64, "pick_time")
        m = _rows(pick_line, np.int64, "pick_line")
        if m != n:
            raise ValueError(f"pick_line has {m} elements but pick_time has {n}")
    if (skipped_event is None) != (skipped_line is None):
        raise ValueError("give both skipped_event and skipped_line, or neither")
    if skipped_event is not None:
        a = _rows(skipped_event, np.int64, "skipped_event")
        b = _rows(skipped_line, np.int64, "skipped_line")
        if a != b:
            raise ValueError(f"skipped_event has {a} elements but skipped_line has {b}")


def _model_path(velocity_model, s_velocity_model, vp_vs):
    """
    ``(velocity_model, s_velocity_model, vp_vs)`` with a path
    ``velocity_model`` read (`aseis.io.as_velocity_model()`), its CRH
    options from ``vp_vs`` and ``s_velocity_model`` (the S CRH file), which
    it takes; other models as given.
    """
    if isinstance(velocity_model, str | os.PathLike):
        options = {"vp_vs": vp_vs, "s_source": s_velocity_model}
        model = aio.as_velocity_model(
            velocity_model,
            program="Hypoinverse",
            only_1d=_catalog.THREE_D_ALTERNATIVE,
            **{k: v for k, v in options.items() if v is not None},
        )
        return model, None, None
    if isinstance(s_velocity_model, str | os.PathLike):
        raise ValueError(
            "s_velocity_model is a path (an S CRH file) only with a path "
            "velocity_model (the P CRH file); with a CrustModel, give a "
            "CrustModel (aseis.hypoinverse.formats.read_crh)"
        )
    return velocity_model, s_velocity_model, vp_vs


def _models(velocity_model, s_velocity_model, vp_vs, s_offset, has_s: bool):
    """The P model and the S model keywords of ``locate_arrays``."""
    for model in (velocity_model, s_velocity_model):
        require_1d(model, "Hypoinverse", _catalog.THREE_D_ALTERNATIVE)
    if isinstance(velocity_model, tuple) and len(velocity_model) == 2:
        velocity_model = velocity_model[1]  # (name, model) from read_crh
    if isinstance(velocity_model, xr.Dataset):
        if s_velocity_model is not None or vp_vs is not None or s_offset is not None:
            raise ValueError(
                "a 1D velocity model (Dataset) has its own S velocities; "
                "s_velocity_model, vp_vs and s_offset apply to CrustModel models"
            )
        p = layered_model(velocity_model, "P")
        # Built only when needed, so a model without usable S velocities
        # still locates P-only catalogs.
        return p, {"s_model": layered_model(velocity_model, "S")} if has_s else {}
    if not isinstance(velocity_model, CrustModel):
        raise TypeError(
            "velocity_model must be a 1D velocity model (an xarray.Dataset, "
            "aseis.core.velocity.layered_model), an aseis.hypoinverse.CrustModel "
            f"or a read_crh result, not "
            f"{type(velocity_model).__name__}"
        )
    s = {"s_model": s_velocity_model, "vp_vs": vp_vs, "s_offset": s_offset}
    return velocity_model, {k: v for k, v in s.items() if v is not None}


def locate(
    catalog,
    stations: StationsLike,
    velocity_model: xr.Dataset | CrustModel | str | os.PathLike,
    *,
    s_velocity_model: CrustModel | str | os.PathLike | None = None,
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
    inplace: bool = False,
    **extra,
):
    """
    Locate the events of a catalog with the Hypoinverse rewrite.

    The catalog settings are those of `aseis.reference.hypoinverse.locate()`,
    which runs the original program on the same inputs. Every setting left
    ``None`` takes its value from `DEFAULTS`; the Hypoinverse command
    each location setting mirrors is in brackets.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        An ObsPy or obsplus pydantic ``Catalog`` (or ``Event``) or event
        tables (`aseis.core.tables.EventTables`, or a mapping of
        table names to DataFrames) with P and S picks (by phase hint, else
        by the phase of the reference origin's arrival that uses the
        pick). Picks on channels without coordinates or without a time,
        and second P or S picks of a channel, are left out with a warning.
    stations : Inventory or DataFrame
        Coordinates of the picked channels (by channel, else the station's
        first channel).
    velocity_model : xarray.Dataset, CrustModel, str or PathLike
        A 1D model (`aseis.core.velocity.layered_model()`), whose top is
        placed at each event's depth datum (stations are on the model
        surface; the depth of the first layer top is not used, only the
        layer thicknesses, and no source is located above the datum) and
        whose S velocities give S travel times; or a `CrustModel`
        (CRH, CRT, CRL or CRV, or the ``(name, model)`` of ``read_crh``)
        for P; or the path of a 1D model file, read with
        `aseis.io.as_velocity_model()` (a CSV table, a CRH file, ...): a
        CRH file is the P layers, with ``vp_vs``{.gd-no-link} or
        ``s_velocity_model`` (the S CRH file) for S, read into a 1D model.
        Hypoinverse supports 1D models only: a 3D model raises
        ``ValueError`` (`aseis.nonlinloc.locate()` takes one).
    s_velocity_model : CrustModel, str or PathLike, optional
        S model for a `CrustModel` P model [SAL]; or, for the path of
        a P CRH file, the path of the S CRH file.
    vp_vs : float, default 1.73
        S time = ``vp_vs``{.gd-no-link} times the P time plus ``s_offset``,
        for a `CrustModel` P model without ``s_velocity_model`` [POS];
        for the path of a P CRH file, the S velocities are P /
        ``vp_vs``{.gd-no-link} (no default: give it or ``s_velocity_model``).
    s_offset : float, default 0.0
        Added to the S times computed from ``vp_vs``{.gd-no-link} (s) [PSM].
    use_catalog_trial : bool, default True
        Start from each event's reference origin (preferred, else last): its
        epicenter (a latitude or longitude of exactly 0 counts as not given,
        as in Hypoinverse's files), its depth below sea level converted to a
        model depth with the depth datum at that epicenter (depths at or
        above the model top count as not given), and its time (else the
        earliest pick). Otherwise each event starts below the station of the
        earliest weighted P, 2 s before it, at ``trial_depth``.
    weight_thresholds : sequence of float, default (0.05, 0.1, 0.2, 0.4)
        Pick uncertainties (s) at or below which weight codes 0, 1, 2 and 3
        are assigned; larger uncertainties, infinite ones too, get code 4
        (unused). A pick's uncertainty is its ``time_errors.uncertainty``;
        where that is missing (or NaN) and a lower uncertainty is given, the
        mean of the lower and upper uncertainties (a missing upper counting
        as 0); an upper uncertainty alone is not used. Picks without
        uncertainty get full weight.
    trial_depth : float or sequence of float, default 5000.0
        Trial depth (m, model depth); with several, the best result is kept
        [ZTR].
    fix_depth : bool, default False
        Hold each depth fixed at its trial depth [ZTR fix flag].
    min_stations : int, default 4
        Fewest weighted readings for a location [MIN].
    reading_error : float, default 0.1
        Assumed reading and timing error (s) [ERR].
    rms_error_factor : float, default 1.0
        Weight of the RMS in the error estimates [ERC].
    max_iterations : int, default 20
        Iterations after which a location stops near its RMS minimum; not a cap [CON].
    min_adjustment : float, default 40.0
        Stop when the hypocentral step is smaller than this (m) [CON].
    min_rms_change : float, default 0.001
        Stop when the RMS changes by less than this (s) [CON].
    dxfix : float, default 7000.0
        Keep the depth fixed until the epicentral step is below this (m)
        [DAM].
    dzmax : float, default 30000.0
        Damp depth steps larger than this (m) [DAM].
    dzair : float, default 0.5
        Fraction of the distance to the model top moved up in place of a step
        into the air [DAM].
    damp : float, default 0.9
        Damping factor of the inversion [DAM].
    eigtol : float, default 0.012
        Smallest singular value used in the inversion [DAM].
    rback : float, default 0.02
        Move back when the RMS increases by more than this (s) [DAM].
    bacfac : float, default 0.6
        Fraction of the last step moved back when the RMS increases [DAM].
    dxmax : float, default 50000.0
        Largest hypocentral step per iteration (m) [DAM].
    d2far : float, default 250000.0
        Stop when the second closest station is farther than this (m) [DAM].
    distance_weighting : tuple, default (4, 50000.0, 1.0, 3.0)
        (start iteration, minimum scale distance in m, taper start and end
        as multiples of the second closest station's distance) [DIS].
    initial_distance_weighting : tuple, default (100, 50000.0, 3.0, 6.0)
        The same, for the iterations before ``distance_weighting`` starts;
        the default start of 100 leaves it off [DI1].
    residual_weighting : tuple, default (4, 0.16, 1.5, 3.0)
        (start iteration, minimum RMS in s, taper start and end as multiples
        of the RMS) [RMS].
    keep_weak_events : bool, default False
        Drop distance and residual weighting when they would leave fewer than
        4 weighted readings [JUN].
    s_weight : float, default 1.0
        Factor applied to all S weights [SWT].
    code_weights : sequence of float, default (1.0, 0.75, 0.5, 0.25)
        Weights of codes 0-3 [WET].
    min_datum_elevation : float, default -120.0
        Lowest station elevation used for the depth datum (m) [GEO].
    legacy_hypoinverse141 : bool, default False
        Reproduce Hypoinverse 1.41's precision accidents and bugs.
    inplace : bool, default False
        Add the origins to the events of ``catalog`` and return it.
        Otherwise ``catalog`` is not changed; an object result shares every
        unchanged object with ``catalog`` (events that were not located,
        and the picks and other origins of the others), so deepcopy the
        result to edit those. Every result event has its own lists.

    Returns
    -------
    Catalog, Event or EventTables
        The catalog, of the kind of ``catalog``, in which every located
        event has a new preferred origin (depth in m below sea level; depth
        type ``"operator assigned"`` for a depth held at its trial with
        ``fix_depth``, else ``"from location"``) with arrivals linked to
        the picks (residual, weight, distance, azimuth and takeoff angle),
        quality, uncertainties and comments with the model depth, depth
        datum, principal errors, remark and quality letter, which
        `origin_table()` gives as columns. Other events are unchanged.
        `locate_arrays()` gives the raw arrays.

    Warns
    -----
    PickSkippedWarning
        Picks without a time, or more than 6 minutes from their event's
        reference minute (skipped as Hypoinverse does).
    MissingStationWarning
        Picks on channels without coordinates.
    DuplicatePickWarning
        Second P or S picks of a channel.
    LocationFailedWarning
        Events that cannot be located, located with fewer than
        ``min_stations`` weighted readings, or whose iterations stopped far
        from the stations (``d2far``); they are unchanged.

    Notes
    -----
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

    Iteration stops when the hypocentral step or the RMS change is below
    ``min_adjustment`` or ``min_rms_change`` or, after ``max_iterations``
    iterations, when the RMS is within ``rback`` of its minimum, but not
    before both weighting start iterations (4 by default) have passed.
    ``max_iterations`` is therefore not a hard cap: a guard stops 100
    iterations after it, and events that iterate past it get remark
    ``"#"``. The damping is halved after 3/5 of ``max_iterations``.

    All warnings subclass `HypoinverseWarning` and, where one
    exists, the shared kind of `aseis.core.warnings`. Objects that
    repeat a resource id within an event (e.g. a pick appended twice) are
    used once, with the shared ``DuplicateWarning``; events that the event
    tables leave out are unchanged, with the shared
    ``EventSkippedWarning`` (`aseis.core.tables`).

    Examples
    --------
    ```python
    import aseis.hypoinverse as hypo
    from aseis import examples

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    depth = located[0].preferred_origin().depth
    print(f"depth {depth:.0f} m (true {ex.truth.depth[0]:.0f} m)")  # 8385 (8387)
    ```

    More in the [Hypoinverse guide](../user-guide/hypoinverse.qmd).
    """
    reject_unknown("locate", extra, _REPLACED)
    T.check_input(catalog, inplace=inplace)
    settings = DEFAULTS.collect(locals(), _SETTINGS)
    use_catalog_trial = DEFAULTS.value("use_catalog_trial", use_catalog_trial)
    thresholds = DEFAULTS.value("weight_thresholds", weight_thresholds)
    weight_codes(np.zeros(0), thresholds)  # checks the thresholds
    velocity_model, s_velocity_model, vp_vs = _model_path(
        velocity_model, s_velocity_model, vp_vs
    )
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
    fixed = bool(DEFAULTS.value("fix_depth", fix_depth))
    return T.output_results(
        catalog, inputs.tables, _results(inputs, out, fixed), inplace=inplace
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


def _results(inputs: _catalog.Inputs, out: dict, fix_depth: bool) -> dict:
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
    aw.warn_events(
        PickSkippedWarning,
        "more than 6 minutes from their event's reference minute left out",
        picks.loc[skipped, "pick_id"],
        noun="pick(s)",
        count=int(skipped.sum()),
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
    # A fixed depth that stayed at its trial (with max_iterations=0 the
    # first step solves for depth too, as in the original).
    held = fix_depth & (out["model_depth"][located] == out["trial_depth"][located])
    return _catalog.results(inputs, solutions, readings, held_depth=held)


def origin_table(catalog) -> pd.DataFrame:
    """
    The Hypoinverse origins of a catalog, with Hypoinverse's own columns.

    Every origin `locate()` (or the reference wrapper) made, as rows of
    the origins table (`aseis.core.tables.to_tables()`), with four more
    columns that QuakeML has no field for. `locate()` keeps them in the
    origin's comments, which ObsPy, obsplus pydantic, event tables and
    QuakeML files all carry, and this function reads them back.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        Anything `aseis.core.tables.to_tables()` reads, e.g. the result
        of `locate()` or a QuakeML file of it read with `obspy.read_events`.

    Returns
    -------
    pandas.DataFrame
        One row per origin whose method is Hypoinverse
        (``smi:local/aseis/method/hypoinverse``), with the origins table's
        columns (``preferred`` marks each event's preferred origin; ``depth``
        in m below sea level) and:

        - ``model_depth``: depth below the model top (m), the depth
          Hypoinverse iterates on and prints (``depth`` is ``model_depth``
          minus ``depth_datum``);
        - ``depth_datum``: elevation of the model top (m above sea level),
          the mean elevation of up to 5 sites within 100000 m at or above
          ``min_datum_elevation``, else the closest station's (0 for
          gradient `CrustModel` models, whose depths are below sea level);
        - ``remark``: Hypoinverse's remark, a key of `REMARKS`: ``" "``
          none, ``"#"`` convergence problem, ``"-"`` depth fixed or a
          parameter unresolved, ``"X"`` hypocenter fixed, ``"O"`` origin
          time fixed (the last two only from `locate_arrays()`'s
          ``trial_fix``);
        - ``quality``: the HYPO71 quality letter, ``"A"`` (best) to
          ``"D"``: the rounded mean of a solution grade (RMS, ``erh``,
          ``erz``) and a station-geometry grade (weighted readings, gap,
          closest distance against the model depth) (``""`` from the
          reference wrapper, which does not read it).

        Comments that are missing give NaN, ``" "`` and ``""``.

    Notes
    -----
    Whether `locate()` held a depth is also in QuakeML's own
    ``depth_type``: ``"operator assigned"`` for a depth held at its trial
    with ``fix_depth``, else ``"from location"`` (the reference wrapper
    always gives ``"from location"``).
    An event that was not located keeps its input origins: compare the
    preferred origin ids before and after `locate()` to find it.
    """
    tables = T.to_tables(catalog, need_origin=False, read_picks=False)
    origins = tables.origins
    mine = origins["method_id"] == f"smi:local/aseis/method/{_catalog.PROGRAM}"
    out = origins[mine.to_numpy()].reset_index(drop=True)
    return out.assign(**_catalog.quality_columns(out["comments"]))
