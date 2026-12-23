"""Earthquake locations with the Hypoinverse rewrite."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

import seis.io as sio
from seis._seis import hypoinverse as _hyp
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import as_1d
from seis.core._params import Defaults, reject_unknown
from seis.core.stations import StationsLike
from seis.core.velocity import _check_metres, is_layered, require_1d
from seis.locate.hypoinverse import _catalog
from seis.locate.hypoinverse._catalog import (
    STATUS,
    check_delays,
    check_thresholds,
    layered_model,
)
from seis.warnings import LocalMinimumWarning, PickSkippedWarning

CrustModel = _hyp.CrustModel
"""
A Hypoinverse P or S velocity model.

Built with ``CrustModel.layered`` (CRH), ``CrustModel.table`` (CRT),
``CrustModel.linear_gradient`` (CRL) or ``CrustModel.gradient_over_halfspace``
(CRV); `seis.locate.hypoinverse.io.read_crh()` and
`seis.locate.hypoinverse.io.read_crt()` also return them.
``CrustModel.ray`` computes travel times and takeoff angles.
"""


def _python_names(settings) -> dict:
    out = dict(settings)
    depths = out.pop("trial_depths")
    out["trial_depth"] = depths[0] if len(depths) == 1 else depths
    if "weight_thresholds" in out:
        out["weight_thresholds"] = tuple(out["weight_thresholds"])
    return out


DEFAULTS = Defaults(_python_names(_hyp.DEFAULTS) | {"trial_depth": None})
"""
Default values of the parameters left ``None``.

From the Rust binding (read-only; ``dict(DEFAULTS)`` is a mutable copy):
the location settings of `locate_arrays()` and `locate()` (those
of the seis reference wrapper's command file), ``vp_vs_ratio`` and
``s_offset``, and the catalog settings of `locate()`. Weightings are
``(start_iteration, cutoff, factor1, factor2)``. ``trial_depth`` is None: an
event starts at its own depth, else at 5000 m.
"""

HYPOINVERSE_DEFAULTS = Defaults(_python_names(_hyp.defaults(hypoinverse=True)))
"""
The location settings as Hypoinverse 1.41 sets them without commands.

Every key is a keyword of `locate_arrays()` and `locate()`; pass them
all, or merged with overrides:

```python
out = hypo.locate_arrays(**data, p_model=crh, **hypo.HYPOINVERSE_DEFAULTS)
own = hypo.HYPOINVERSE_DEFAULTS | {"trial_depth": 10000.0}
located = hypo.locate(cat, inv, model, **own)
```

They differ from `DEFAULTS` in ``trial_depth`` (7000 m, for every event) and
``reading_error`` (0.15 s).
"""

#: The location settings: the keywords both `locate_arrays()` and
#: `locate()` take, with the binding's names.
_SETTINGS = (
    "trial_depth",
    "fix_depth",
    "min_picks",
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
        "distance_weighting=(4, 50000, 1, 3) (m); see seis.locate.hypoinverse.DEFAULTS"
    ),
    "workdir": "the rewrite runs in memory and writes no files",
    "timeout": "the rewrite runs in memory; there is no program to stop",
}


#: Depths below the model top (m) from which `locate()` starts each event with a
#: free depth again, to find those whose location depends on the start.
_SECOND_STARTS = (500.0, 12000.0)


def _binding(settings: dict) -> dict:
    """Location settings with the binding's names."""
    out = dict(settings)
    depth = out.pop("trial_depth", None)
    if depth is not None:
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
    vp_vs_ratio: float | None = None,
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
    min_picks: int | None = None,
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
    _debug_input_addresses: bool | None = None,
) -> dict:
    r"""
    Locate many events from arrays.

    Every setting left ``None`` takes its value from `DEFAULTS`; pass
    ``**HYPOINVERSE_DEFAULTS`` for Hypoinverse 1.41's own. The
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
        P velocity model (m/s; one in km/s raises ``ValueError``).
    s_model : CrustModel, optional
        S velocity model; otherwise S times are ``vp_vs_ratio`` times the P times
        plus ``s_offset`` [SAL].
    vp_vs_ratio : float, default 1.73
        Ratio of S to P travel times without ``s_model`` [POS].
    s_offset : float, default 0.0
        Added to the S times computed from ``vp_vs_ratio`` (s) [PSM].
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
        Trial origin time of each event (s, on the time scale of
        ``pick_time``; NaN for none).
    trial_fix : array_like of int, optional
        0 free, 1 depth, 2 hypocenter (given an epicenter), 3 hypocenter and
        origin time (given both); 2 and 3 otherwise fix only the depth.
    trial_depth : float or sequence of float, default 5000.0
        Trial depth (m, model depth); with several, the best result is kept
        [ZTR]. A depth within 200 m of a layer top of the model, also one
        from an event's own origin, starts 500 m below that top, because a
        start at a layer top can trap the depth. If the layer there is
        thinner than 1 km, the start is 500 m below the next top, or in the
        middle of the next layer if that is thin too. Fixed depths and
        ``legacy_hypoinverse141`` start as given.
    fix_depth : bool, default False
        Hold each depth fixed at its trial depth [ZTR fix flag].
    min_picks : int, default 4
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
        Smallest singular value used in the inversion, as
        ``singular_values``: of the derivative matrix as Hypoinverse scales
        it, so no SI unit applies [DAM].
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

    Returns
    -------
    dict of numpy.ndarray or pyarrow.Array
        Columns per event: status (see `STATUS`), invalid_pick (row
        of the first invalid pick, -1 for an invalid trial or none),
        origin_time (s, on the time scale of the picks), latitude and
        longitude (degrees), depth (m below sea level), model_depth (m,
        as the trial depths), depth_datum (m above sea level),
        datum_stations, rms (s), erh and erz (m), error_axis_length (m),
        error_axis_azimuth (degrees clockwise from north) and
        error_axis_dip (degrees down), each (n, 3), covariance (n, 4, 4;
        origin time in s, north, east and depth down in m),
        singular_values (n, 4; of the weighted derivative matrix as
        Hypoinverse scales it, an origin-time column with no unit and
        spatial columns in s/km, so no SI unit applies; 0 past the
        parameters solved for), n_weighted, n_s_weighted, n_valid, gap
        (degrees), min_distance (m), iterations, n_free, remark (``" "``,
        ``"#"``, ``"-"``, ``"X"`` or ``"O"``, see `REMARKS`) and quality
        (``"A"`` to ``"D"``, blank when not located) as pyarrow string arrays,
        stopped_far (iterations stopped because the second closest station
        was beyond ``d2far``) and trial_depth (m, model depth, as given).
        Per pick,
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
    ``n_valid`` counts the readings with weight codes 0-3; and ``rms`` is,
    over the ``pick_weight`` $w_k$ and ``pick_residual`` $r_k$ of the
    event's readings,

    $$
    \mathrm{RMS} = \sqrt{\sum_k (w_k r_k)^2 \Big/ \sum_k w_k^2} .
    $$

    Errors, as Hypoinverse's (``hysol.for``): with the singular values
    $s_j$ and right singular vectors $\mathbf{v}_j$ of the weighted
    derivative matrix (``singular_values``), ``covariance`` is

    $$
    \mathbf{C} = \left(\sigma_r^2 + f\,\mathrm{RMS}^2\right) \sum_j
    \frac{\mathbf{v}_j \mathbf{v}_j^T}{s_j^2 + \epsilon^2}
    $$

    with $\sigma_r$ ``reading_error``, $f$ ``rms_error_factor`` and
    $\epsilon$ ``eigtol`` (a parameter not solved for gets the variance
    999 km²), computed in s and km (an origin-time
    column with no unit, spatial columns in s/km) and
    returned in s and m: each spatial row and column scaled by 1000.
    ``error_axis_length`` are $L_i = \min(\sqrt{\lambda_i}, 99\,000\ \mathrm{m})$,
    with $\lambda_i$ the eigenvalues of its spatial $3 \times 3$ block and
    $\mathbf{e}_i$ its unit eigenvectors (components east $x$, north $y$,
    down $z$), and

    $$
    \mathrm{ERH} = \max_i L_i\sqrt{e_{i,x}^2 + e_{i,y}^2},
    \qquad \mathrm{ERZ} = \max_i L_i\,|e_{i,z}| ,
    $$

    one standard deviation, also capped at 99 000 m. The
    location step and the weights are in
    [About Hypoinverse](../about/hypoinverse.qmd#method).

    Arrays of the right dtype (float64, int64) are used without copying,
    and the models are shared, not copied.

    Text columns are pyarrow string arrays, as in every seis array result:
    ``pd.array(a, dtype="str")`` gives pandas strings, ``a.to_pylist()`` a
    list and ``a[i].as_py()`` one ``str``; a pyarrow scalar never equals a
    ``str``.
    """
    settings = _binding(DEFAULTS.collect(locals(), _SETTINGS))
    _check_units(p_model, "p_model")
    _check_units(s_model, "s_model")
    f, i = np.float64, np.int64
    options = {
        "vp_vs_ratio": vp_vs_ratio,
        "s_offset": s_offset,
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
    return out


def _model_path(velocity_model, s_velocity_model, vp_vs_ratio):
    """
    ``(velocity_model, s_velocity_model, vp_vs_ratio)`` with a path
    ``velocity_model`` read (`seis.io.as_velocity_model()`), its CRH
    options from ``vp_vs_ratio`` and ``s_velocity_model`` (the S CRH file), which
    it takes; other models as given, a `read_crh` result as its model.
    """
    if isinstance(velocity_model, str | os.PathLike):
        options = {"vp_vs_ratio": vp_vs_ratio, "s_source": s_velocity_model}
        model = sio.as_velocity_model(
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
            "CrustModel (seis.locate.hypoinverse.io.read_crh)"
        )
    if isinstance(velocity_model, tuple) and len(velocity_model) == 2:
        velocity_model = velocity_model[1]  # (name, model) from read_crh
    return velocity_model, s_velocity_model, vp_vs_ratio


def _check_units(model, name: str) -> None:
    """Refuse a `CrustModel` of any kind whose velocities are in km/s."""
    if isinstance(model, CrustModel):
        _check_metres(np.array([model._fastest]), name)


def _models(velocity_model, s_velocity_model, vp_vs_ratio, s_offset):
    """The P model and the S model keywords of ``locate_arrays``; none for a
    1D model (a table), whose S model `locate()` builds when needed."""
    for model in (velocity_model, s_velocity_model):
        require_1d(model, "Hypoinverse", _catalog.THREE_D_ALTERNATIVE)
    if is_layered(velocity_model):
        if (
            s_velocity_model is not None
            or vp_vs_ratio is not None
            or s_offset is not None
        ):
            raise ValueError(
                "a 1D velocity model (a table) has its own S velocities; "
                "s_velocity_model, vp_vs_ratio and s_offset apply to CrustModel models"
            )
        return layered_model(velocity_model, "P"), {}
    if not isinstance(velocity_model, CrustModel):
        raise TypeError(
            "velocity_model: must be a 1D velocity model (a table, "
            "seis.core.velocity.layered_model), an "
            "seis.locate.hypoinverse.CrustModel "
            f"or a read_crh result, got "
            f"{type(velocity_model).__name__}"
        )
    _check_units(velocity_model, "velocity_model")
    _check_units(s_velocity_model, "s_velocity_model")
    s = {"s_model": s_velocity_model, "vp_vs_ratio": vp_vs_ratio, "s_offset": s_offset}
    return velocity_model, {k: v for k, v in s.items() if v is not None}


def locate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | CrustModel | str | os.PathLike,
    *,
    s_velocity_model: CrustModel | str | os.PathLike | None = None,
    vp_vs_ratio: float | None = None,
    s_offset: float | None = None,
    use_catalog_trial: bool | None = None,
    weight_thresholds: Sequence[float] | None = None,
    delays: Sequence[tuple[str, str, float]] | pd.DataFrame | None = None,
    trial_depth: float | Sequence[float] | None = None,
    fix_depth: bool | None = None,
    min_picks: int | None = None,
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
    **extra,
):
    """
    Locate the events of a catalog with Hypoinverse.

    Every setting left ``None`` takes its value from `DEFAULTS`; the
    Hypoinverse command each location setting mirrors is in brackets.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        An ObsPy or pydantic ``Catalog`` (or ``Event``) or event
        tables (`seis.core.tables.EventTables`, or a mapping of
        table names to DataFrames) with P and S picks (by phase hint, else
        by the phase of the reference origin's arrival that uses the
        pick): the first P and the first S pick of each event at a station
        (`seis.core.select.first_picks()`). The others, rejected picks
        (``evaluation_status``), and picks on channels without coordinates
        or without a time are left out with a warning.
    stations : Inventory or DataFrame
        Coordinates of the picked channels: the receiver of each pick
        (`seis.core.stations.StationLookup`: by channel, else location,
        else station, in the epoch of the pick time), at the elevation of
        its sensor (`seis.core.stations.receiver_elevation()`; at sea level
        without an elevation).
    velocity_model : pandas.DataFrame, CrustModel, str or PathLike
        A 1D model (`seis.core.velocity.layered_model()`), whose top is
        placed at each event's depth datum (stations are on the model
        surface; the depth of the first layer top is not used, only the
        layer thicknesses, and no source is located above the datum) and
        whose S velocities give S travel times; or a `CrustModel`
        (CRH, CRT, CRL or CRV, or the ``(name, model)`` of ``read_crh``)
        for P; or the path of a 1D model file, read with
        `seis.io.as_velocity_model()` (a CSV table, a CRH file, ...): a
        CRH file is the P layers, with ``vp_vs_ratio`` or
        ``s_velocity_model`` (the S CRH file) for S, read into a 1D model.
        Hypoinverse supports 1D models only: a 3D model raises
        ``ValueError`` (`seis.locate.nonlinloc.locate()` takes one).
    s_velocity_model : CrustModel, str or PathLike, optional
        S model for a `CrustModel` P model [SAL]; or, for the path of
        a P CRH file, the path of the S CRH file.
    vp_vs_ratio : float, default 1.73
        S time = ``vp_vs_ratio`` times the P time plus ``s_offset``,
        for a `CrustModel` P model without ``s_velocity_model`` [POS];
        for the path of a P CRH file, the S velocities are P /
        ``vp_vs_ratio`` (no default: give it or ``s_velocity_model``).
    s_offset : float, default 0.0
        Added to the S times computed from ``vp_vs_ratio`` (s) [PSM].
    use_catalog_trial : bool, default True
        Start from each event's reference origin (preferred, else last): its
        epicenter (a latitude or longitude of exactly 0 counts as not given,
        as in Hypoinverse's files), its time (else the earliest pick) and,
        without ``trial_depth``, its depth. Otherwise each event starts below
        the station of the earliest weighted P, 2 s before it.
    weight_thresholds : sequence of float, default (0.05, 0.1, 0.2, 0.4)
        Pick uncertainties (s) at or below which weight codes 0, 1, 2 and 3
        are assigned (1 to 4 finite, non-negative values in increasing
        order); larger uncertainties get code 4 (unused). A pick's
        uncertainty follows seis's shared rule
        (`seis.core.select.derived_uncertainty()`): its
        ``time_errors.uncertainty``, else the mean of the lower and upper
        uncertainties, else the one given, as one standard deviation: one
        at a confidence level is converted. Picks without uncertainty get
        full weight; picks with an infinite or negative one are left out
        with a `PickSkippedWarning`.
    delays : sequence of (str, str, float) or pandas.DataFrame, default ()
        Station delays ``(station, phase, delay s)``, phase ``"P"`` or
        ``"S"``, or the table that `seis.locate.invert_velocity_model()`
        returns, added to the calculated travel times of every channel of
        the station (Hypoinverse's station delays; the same form as
        `seis.locate.nonlinloc.locate()`'s ``delays``). The station is a
        station code, or ``NET.STA`` where several networks of
        ``stations`` use the code (a bare code is then refused). A station
        and phase not listed has no delay; a station not in ``stations``
        raises ``ValueError``. They stand in for structure the 1D
        model leaves out, such as slow sediments under a station; calibrate
        them on events of known location (see the
        [Hypoinverse guide](../user-guide/hypoinverse.qmd#station-residuals)).
        Each arrival's ``time_correction`` is its delay (none where 0).
    trial_depth : float or sequence of float, optional
        Trial depth (m, model depth) [ZTR]; with several, the best result is
        kept. One that you give counts for every event. Without one, an event
        starts at its own depth (below the model top), else at 5000 m. A depth
        within 200 m of a layer top of the model, also one
        from an event's own origin, starts 500 m below that top, because a
        start at a layer top can trap the depth. If the layer there is
        thinner than 1 km, the start is 500 m below the next top, or in the
        middle of the next layer if that is thin too. Fixed depths and
        ``legacy_hypoinverse141`` start as given.
    fix_depth : bool, default False
        Hold each depth fixed at its trial depth [ZTR fix flag]. Hypoinverse has
        no sources above its model: a fixed depth above the top is held at the
        top.
    min_picks : int, default 4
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
        Smallest singular value used in the inversion, as
        ``singular_values``: of the derivative matrix as Hypoinverse scales
        it, so no SI unit applies [DAM].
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
    **extra
        No other keywords: an unknown one raises ``TypeError``, as Python
        does, and a keyword of the original program or of the former API
        raises ``TypeError`` naming its replacement.

    Returns
    -------
    Catalog, Event or EventTables
        The catalog, of the kind of ``catalog``, in which every located
        event has a new preferred origin (depth in m below sea level; depth
        type ``"operator assigned"`` for a depth held at its trial with
        ``fix_depth``, else ``"from location"``) with arrivals linked to
        the picks (residual, weight, distance, azimuth, takeoff angle and
        the station delay as ``time_correction``),
        quality, uncertainties and comments with the model depth, depth
        datum, principal errors, remark and quality letter, which
        `origin_table()` gives as columns. Other events are unchanged.
        `locate_arrays()` gives the raw arrays. ``catalog`` is not changed.
        An ObsPy result is immutable (`seis.core.to_catalog()`) and shares
        every unchanged object with it (events that were not located, and
        the picks and other origins of the others); `seis.core.to_obspy()`
        gives an editable copy. A pydantic result shares them too: deepcopy
        it to edit them.

    Warns
    -----
    PickSkippedWarning
        Rejected picks, picks without a station code or of a phase seis does
        not know, without a time or with an infinite or negative time
        uncertainty, or more than 6 minutes from their event's reference
        minute (skipped as Hypoinverse does).
    MissingStationWarning
        Picks on channels without coordinates.
    MissingElevationWarning
        Stations without an elevation, taken at sea level.
    DuplicatePickWarning
        Second P or S picks of an event at a station.
    LocationFailedWarning
        Events that cannot be located, located with fewer than
        ``min_picks`` weighted readings, or whose iterations stopped far
        from the stations (``d2far``); they are unchanged.
    LocalMinimumWarning
        Events that a start 500 m or 12000 m below the model top takes to a
        depth more than 1000 m away with an RMS lower by a fifth or more, and
        by more than 0.01 s: their depth may be wrong by more than its
        uncertainty. The warning names both depths and their RMS; the lower RMS
        need not be the right one, as with a wrong velocity model. The result is
        that of ``trial_depth`` all the same. Not given with ``fix_depth``.

    Notes
    -----
    The uncertainties hold for errors of the picks, not for a wrong velocity
    model: with a made-up 3D earth located in its mean model by depth, 4 % of the
    epicentres were inside their stated errors.

    Parameters and models are checked before the catalog is read. The
    settings are those of `seis.test.reference.hypoinverse.locate()`, which runs
    the original program on the same inputs.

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

    Objects that repeat a resource id within an event (e.g. a pick appended
    twice) are used once, with a `DuplicateWarning`; events that the event
    tables leave out are unchanged, with an `EventSkippedWarning`
    (`seis.core.tables`).

    Examples
    --------
    ```python
    import seis.locate.hypoinverse as hypo
    from seis import examples

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    depth = located.origins.query("preferred")["depth"].iloc[0]
    print(f"depth {depth:.0f} m (true {ex.truth.depth[0]:.0f} m)")  # 8385 (8387)
    ```

    More in the [Hypoinverse guide](../user-guide/hypoinverse.qmd).
    """
    reject_unknown("locate", extra, _REPLACED)
    T.check_input(catalog)
    settings = DEFAULTS.collect(locals(), _SETTINGS)
    use_catalog_trial = DEFAULTS.value("use_catalog_trial", use_catalog_trial)
    thresholds = DEFAULTS.value("weight_thresholds", weight_thresholds)
    check_thresholds(thresholds)
    station_delays = check_delays(DEFAULTS.value("delays", delays))
    velocity_model, s_velocity_model, vp_vs_ratio = _model_path(
        velocity_model, s_velocity_model, vp_vs_ratio
    )
    p_model, s_kw = _models(velocity_model, s_velocity_model, vp_vs_ratio, s_offset)
    # Bad settings and models fail before the catalog is read.
    _hyp.check_params(p_model=p_model, **s_kw, **_binding(settings))
    inputs = _catalog.collect(
        catalog,
        stations,
        weight_thresholds=thresholds,
        use_catalog_trial=use_catalog_trial,
    )
    if is_layered(velocity_model) and (inputs.picks["phase"] == "S").any():
        # Built only when needed, so a model without usable S velocities
        # still locates P-only catalogs.
        s_kw = {"s_model": layered_model(velocity_model, "S")}
    if use_catalog_trial and trial_depth is None:
        _catalog.trial_model_depths(inputs, p_model, **_binding(settings))
    data: dict[str, Any] = dict(
        **inputs.arrays(),
        **inputs.delays(station_delays),
        p_model=p_model,
        station_site=inputs.station_site,
        **inputs.trials(),
        **s_kw,
    )
    out = locate_arrays(**(data | settings))
    fixed = bool(DEFAULTS.value("fix_depth", fix_depth))
    if not fixed and DEFAULTS.value("max_iterations", max_iterations) > 0:
        _warn_other_minimum(inputs, out, data, settings)
    return T.output_results(catalog, inputs.tables, _results(inputs, out, fixed))


def _warn_other_minimum(
    inputs: _catalog.Inputs, out: dict, data: dict, settings: dict
) -> None:
    """
    One `LocalMinimumWarning` for the located events of ``out`` (located from
    ``data`` with ``settings``) which one of the starts at `_SECOND_STARTS`
    takes to a depth more than 1000 m away with a clearly lower RMS: by a fifth
    or more, and by more than 0.01 s, with the same number of weighted readings
    or one less at most, as leaving out readings lowers the RMS too. Each start
    is checked for itself, and of those that pass the one with the lowest RMS is
    named. ``out`` stays as it is.
    """
    free = {"trial_model_depth": np.full(len(inputs.events), np.nan)}
    rms = out["rms"]
    located = (out["status"] == 0) & ~out["stopped_far"]
    other, other_depth = np.full(len(rms), np.inf), np.full(len(rms), np.nan)
    for start in _SECOND_STARTS:
        trial = {"trial_depth": data["p_model"].min_depth + start}
        second = _hyp.locate(**data | free, **_binding(settings | trial))
        better = (
            located
            & (second["status"] == 0)
            & ~second["stopped_far"]
            & (np.abs(out["depth"] - second["depth"]) > 1000.0)
            & (second["rms"] < 0.8 * rms)
            & (rms - second["rms"] > 0.01)
            & (second["n_weighted"] >= out["n_weighted"] - 1)
            & (second["rms"] < other)
        )
        other[better] = second["rms"][better]
        other_depth[better] = second["depth"][better]
    ids = inputs.events["event_id"].to_numpy(dtype=object)
    _warn.warn_events(
        LocalMinimumWarning,
        "for which another start finds another depth with a clearly lower RMS, so "
        "that the depth given may be wrong by more than its uncertainty; the lower "
        "RMS need not be the right one: compare the depths from several starts "
        "(trial_depth) with what is known of the area",
        [
            f"{ids[k]} (given {out['depth'][k]:.0f} m, RMS {rms[k]:.2g} s; "
            f"other {other_depth[k]:.0f} m, RMS {other[k]:.2g} s)"
            for k in np.flatnonzero(np.isfinite(other))
        ],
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
    _warn.warn_events(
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
        "remark": pd.array(out["remark"], dtype="str")[located],
        "quality": pd.array(out["quality"], dtype="str")[located],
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
        "delay": out["pick_delay"][rows],
    }
    # A fixed depth that stayed at its trial (with max_iterations=0 the
    # first step solves for depth too, as in the original).
    held = fix_depth & (out["model_depth"][located] == out["trial_depth"][located])
    return _catalog.results(
        inputs, solutions, readings, held_depth=held, pick_rows=np.flatnonzero(rows)
    )


def origin_table(catalog) -> pd.DataFrame:
    """
    The Hypoinverse origins of a catalog, with Hypoinverse's own columns.

    Every origin `locate()` (or the reference wrapper) made, as rows of
    the origins table (`seis.core.tables.to_tables()`), with four more
    columns that QuakeML has no field for. `locate()` keeps them in the
    origin's comments, which ObsPy, pydantic, event tables and
    QuakeML files all carry, and this function reads them back.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        Anything `seis.core.tables.to_tables()` reads, e.g. the result
        of `locate()` or a QuakeML file of it read with `obspy.read_events`.

    Returns
    -------
    pandas.DataFrame
        One row per origin whose method is Hypoinverse
        (``smi:local/seis/method/hypoinverse``), with the origins table's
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
    mine = origins["method_id"] == f"smi:local/seis/method/{_catalog.PROGRAM}"
    out = origins[mine.to_numpy()].reset_index(drop=True)
    return out.assign(**_catalog.quality_columns(out["comments"]))
