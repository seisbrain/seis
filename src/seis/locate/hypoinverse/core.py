"""Earthquake locations with the Hypoinverse rewrite."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from functools import partial

import numpy as np
import pandas as pd

import seis.io as sio
from seis._seis import hypoinverse as _hyp
from seis.core import _warn
from seis.core import tables as T
from seis.core._params import (
    Defaults,
    check_given,
    check_settings,
    compiled_names,
    takes_settings,
)
from seis.core.stations import StationsLike
from seis.core.velocity import (
    _check_metres,
    _checked_layers,
    _with_vs,
    is_layered,
    old_form,
    require_1d,
)
from seis.locate._failed import output_results, warn_not_located
from seis.locate.hypoinverse import _catalog
from seis.warnings import PickSkippedWarning

CrustModel = _hyp.CrustModel
"""
A Hypoinverse velocity model of P or of S, for a `velocity_model` or
`s_velocity_model` of `seis.locate.hypoinverse.locate()` that isn't a table.

Built with ``CrustModel.layered`` (CRH), ``CrustModel.table`` (CRT),
``CrustModel.linear_gradient`` (CRL) or ``CrustModel.gradient_over_halfspace``
(CRV); `seis.locate.hypoinverse.io.read_crh()` and
`seis.locate.hypoinverse.io.read_crt()` also return them.
``CrustModel.ray`` computes travel times and takeoff angles.
"""

#: The format of a CRH file (`seis.io.formats()`).
_CRH = "hypoinverse.crh"

#: The parameters of the binding that are options of `locate()`.
_OPTIONS = (
    "vp_vs_ratio",
    "trial_depths",
    "fix_depth",
    "min_picks",
    "pick_uncertainty",
    "full_weight_distance",
)

SETTINGS = Defaults({k: v for k, v in _hyp.DEFAULTS.items() if k not in _OPTIONS})
"""
The ``settings`` of `locate()` and their defaults, under Hypoinverse's own
names, lengths in m and times in s (``weight_thresholds`` is seis's). Give only
those that you change. The function's docstring says what each one does.
"""


def _wrong_pair(name: str, model) -> TypeError:
    """The error for a ``model`` that is none of those that go together."""
    return TypeError(
        f"{name}: got {type(model).__name__}. There are a table "
        "(seis.core.velocity.layered_model) or a file of one; a CRH file with "
        "vp_vs_ratio or a CRH file as s_velocity_model; and a CrustModel with "
        "vp_vs_ratio or a CrustModel as s_velocity_model"
    )


def _models(velocity_model, s_velocity_model, vp_vs_ratio):
    """
    The velocity model, a table or a `CrustModel`, the binding's keywords for
    the S velocities of a `CrustModel` (none for a table, which gets them by
    ``vp_vs_ratio`` where it has none), and whether it is a CRH file, whose
    depths are below the ground. A CRH file takes ``vp_vs_ratio`` or
    ``s_velocity_model``, a second file, and is a table then.
    """
    is_crh = False
    velocity_model = old_form(velocity_model, "Hypoinverse")
    given = {"velocity_model": velocity_model, "s_velocity_model": s_velocity_model}
    for model in given.values():
        if not isinstance(model, str | os.PathLike):
            require_1d(model, "Hypoinverse", _catalog.THREE_D_ALTERNATIVE)
    if isinstance(velocity_model, str | os.PathLike):
        if not isinstance(s_velocity_model, str | os.PathLike | None):
            raise _wrong_pair("s_velocity_model", s_velocity_model)
        options = {"vp_vs_ratio": vp_vs_ratio, "s_source": s_velocity_model}
        try:
            table = sio.as_velocity_model(
                velocity_model,
                program="Hypoinverse",
                only_1d=_catalog.THREE_D_ALTERNATIVE,
                **{k: v for k, v in options.items() if v is not None},
            )
        except TypeError as error:  # (a file of a table takes no second one)
            raise _wrong_pair("s_velocity_model", s_velocity_model) from error
        is_crh = sio.detect_format(velocity_model, "velocity_model") == _CRH
        velocity_model = table
        vp_vs_ratio = s_velocity_model = None
    if is_layered(velocity_model):
        if s_velocity_model is not None:
            raise ValueError(
                "s_velocity_model: a table has its own S velocities (vs), or gets "
                "them by vp_vs_ratio"
            )
        return _checked_layers(_with_vs(velocity_model, vp_vs_ratio)), {}, is_crh
    models = {"velocity_model": velocity_model}
    if s_velocity_model is not None:
        models["s_velocity_model"] = s_velocity_model
    for name, model in models.items():
        if not isinstance(model, CrustModel):
            raise _wrong_pair(name, model)
        # (of any kind, in m/s and not km/s)
        _check_metres(np.array([model._fastest]), name)
    if (vp_vs_ratio is None) == (s_velocity_model is None):
        raise ValueError(
            "velocity_model: a CrustModel has the P velocities alone: give either "
            "vp_vs_ratio or s_velocity_model"
        )
    if s_velocity_model is not None:
        return velocity_model, {"s_model": s_velocity_model}, False
    return velocity_model, {"vp_vs_ratio": vp_vs_ratio}, False


@compiled_names(pick_uncertainty="reading_error")
@takes_settings(SETTINGS)
def locate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | CrustModel | str | os.PathLike,
    *,
    vp_vs_ratio: float | None = None,
    s_velocity_model: CrustModel | str | os.PathLike | None = None,
    delays: Sequence[tuple[str, str, float]] | pd.DataFrame | None = None,
    start_from: str = "catalog",
    trial_depths: float | Sequence[float] | None = None,
    fix_depth: bool = False,
    min_picks: int = 4,
    reading_error: float = 0.1,
    full_weight_distance: float = 50000.0,
    settings: Mapping | None = None,
):
    """
    Locate the events of a catalog in a layered velocity model.

    Hypoinverse (Klein, 2002) moves each event from a start in damped least
    squares steps until the residuals of its P and S picks stop falling.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Events with picks: anything `seis.core.to_tables()` reads. Of each event the
        first P and the first S pick at a station count. A pick uncertainty above 0.4 s
        takes the pick out (``weight_thresholds`` of `SETTINGS`).
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m).
    velocity_model : pandas.DataFrame, CrustModel, str or PathLike
        A 1D model (`seis.core.velocity.layered_model()`), the path of a file
        of one, or a `CrustModel` of the P velocities. Its depths are below
        sea level, and for each event it begins at the mean elevation of the
        stations closest to the start: layers above that are left out, and a
        model that starts deeper has its first layer extended up to it. The
        depths of a CRH file and of a CRH or CRT `CrustModel` are below the
        ground instead.
    vp_vs_ratio : float, optional
        Ratio of the P to the S velocity, for a table without ``vs``, a CRH
        file or a `CrustModel`, which have the P velocities alone.
    s_velocity_model : CrustModel, str or PathLike, optional
        The S velocities instead: a second `CrustModel`, or a second CRH file.
    delays : sequence of (str, str, float) or pandas.DataFrame, optional
        [Station delays](../user-guide/hypoinverse.qmd#station-residuals)
        ``(station, phase, delay)`` in s, positive where the picks come late
        (one of P leaves S alone), or the table of
        `seis.locate.invert_velocity_model()` or of
        `seis.locate.hypoinverse.io.read_inputs()`. The station is a code, or
        ``NET.STA`` where two networks use it.
    start_from : str, default "catalog"
        ``"catalog"``: each event starts at the epicentre and time of its
        preferred origin (else its last one). ``"station"``: below the station
        with the earliest P, as an event without an epicentre always does.
    trial_depths : float or sequence of float, optional
        Depth at which every event starts (m below those stations, in a
        gradient model below sea level); of several, the usable result with the
        smallest residuals stays. Without it, an event starts at the depth of
        its origin, or at 5000 m if it has none or one above the model. The
        depth found can depend on the start, and nothing in the result says so
        ([how to check](../user-guide/hypoinverse.qmd#unresolved-depths)).
    fix_depth : bool, default False
        Hold the depths where they start, an origin above the top of the model
        at the top. An event without a depth is not located.
    min_picks : int, default 4
        Fewest picks that locate an event, 4 or more. Those count that keep a
        weight above 0.1, where the mean weight of the picks is 1.
    reading_error : float, default 0.1
        Error of the picks (s), from which the uncertainties are computed. The
        uncertainties of the picks themselves only weight them.
    full_weight_distance : float, default 50000.0
        Stations count fully up to this distance (m), less and less beyond it,
        and not at all from three times it. Where the second closest station is
        farther, its distance takes the place of this one.
    settings : dict, optional
        Hypoinverse's other parameters by its own names, only those you change, such
        as ``{"dxfix": 10000.0}``:

        - ``itrdis``, default 4: Iteration from which far stations count less.
        - ``disw1``, default 1: Far stations count less from this times the scale
          distance: ``full_weight_distance``, or the distance of the second closest
          station if that is larger.
        - ``disw2``, default 3: Far stations don't count at all from this times the
          scale distance.
        - ``itrdi1``, default 100: Iteration from which another such rule holds, for
          the stations that the first one leaves at full weight, so for all before
          ``itrdis``. With 100 it holds only in locations that take more iterations.
        - ``discu1``, default 50000: Least scale distance (m) of that other rule.
          Like ``disw11`` and ``disw21`` it has no effect before iteration
          ``itrdi1``.
        - ``disw11``, default 3: Stations count less from this times the scale
          distance of that rule.
        - ``disw21``, default 6: Stations don't count at all from this times it.
        - ``itrres``, default 4: Iteration from which large residuals count less.
        - ``rmscut``, default 0.16: Residuals are compared with the RMS residual, or
          with this (s) if it is larger.
        - ``rmsw1``, default 1.5: Residuals count less from this times the value
          they are compared with.
        - ``rmsw2``, default 3: Residuals don't count at all from this times that
          value.
        - ``ljunk``, default False: Locate an event without the rules of distance
          and residuals where they would leave fewer than 4 picks, instead of giving
          it up.
        - ``weight_thresholds``, default (0.05, 0.1, 0.2, 0.4): Largest
          uncertainties (s) of the weight codes 0 to 3; a pick above the last has no
          weight. The name is seis's, as Hypoinverse reads codes.
        - ``wtvals``, default (1.0, 0.75, 0.5, 0.25): Weights of the codes 0 to 3.
          Without pick uncertainties every pick has code 0.
        - ``swt``, default 1: Weight of S beside P.
        - ``posb``, default 0: Constant (s) added to the S times that
          ``vp_vs_ratio`` gives, for a ``CrustModel`` only.
        - ``ielmin``, default -120: Lowest station (m above sea level) that counts
          for the [depth datum](../user-guide/hypoinverse.qmd#depth-datum); without
          one the closest station does. No effect in a gradient model, which has
          none.
        - ``itrlim``, default 20: Iterations, 1 or more with ``fix_depth``, after
          which the location ends as soon as the RMS is near its smallest value,
          with the remark ``#``. It is no hard limit.
        - ``dquit``, default 40: A step shorter than this (m) ends the location.
        - ``drqt``, default 0.001: A change of the RMS by less than this (s) ends
          the location too.
        - ``dxfix``, default 7000: The depth stays at the start until a step of the
          epicentre is shorter than this (m). Like ``dzmax`` and ``dzair`` it has no
          effect with ``fix_depth``.
        - ``dzmax``, default 30000: Longer depth steps (m) are damped.
        - ``dzair``, default 0.5: A step that would end above the model goes up by
          this part of the depth.
        - ``dxmax``, default 50000: Longest step (m).
        - ``d2far``, default 250000: An event whose second closest station is
          farther than this (m) is given up.
        - ``damp``, default 0.9: Factor of every step.
        - ``eigtol``, default 0.012: Directions with a smaller singular value are
          left out: unresolved, remark ``-``. It has Hypoinverse's own scale, not
          that of SI units.
        - ``rback``, default 0.02: If the RMS rises by more than this (s), the event
          goes back by ``bacfac``.
        - ``bacfac``, default 0.6: The part of the step by which it goes back.
        - ``ercof``, default 1: Weight of the RMS residual beside ``reading_error``
          in ERH and ERZ.

    Returns
    -------
    Catalog, Event or EventTables
        The catalog, of the kind given. Each located event has a new preferred
        origin (depth in m below sea level) with its uncertainties, RMS
        residual and gap, and arrivals with the residual and weight of each
        pick. The others keep their origins; a warning names them and a comment
        of the event says why.
        `origin_table()` has Hypoinverse's own values besides.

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
    return _locate(False, **locals())


def _locate(
    legacy: bool,
    catalog,
    stations: StationsLike,
    velocity_model,
    *,
    vp_vs_ratio,
    s_velocity_model,
    delays,
    start_from: str,
    trial_depths,
    fix_depth: bool,
    reading_error,
    settings: Mapping | None,
    **options,
):
    """`locate()`, or with ``legacy`` that of `seis.locate.hypoinverse.legacy`."""
    check_given({"reading_error": reading_error, **options})
    options["pick_uncertainty"] = reading_error
    _catalog.check_start(start_from)
    if fix_depth and start_from == "station" and trial_depths is None:
        raise ValueError(
            "fix_depth: give the depth, trial_depths, as start_from='station' has none"
        )
    model, s_model, is_crh = _models(velocity_model, s_velocity_model, vp_vs_ratio)
    without = () if "vp_vs_ratio" in s_model else ("posb",)
    settings = check_settings(settings, SETTINGS, without, "S velocities")
    thresholds = _catalog.check_thresholds(
        settings.pop("weight_thresholds", SETTINGS["weight_thresholds"])
    )
    if "posb" in settings:
        s_model["posb"] = settings.pop("posb")
    station_delays = _catalog.check_delays(
        () if delays is None else delays, vp_vs_ratio
    )
    params = {"fix_depth": fix_depth, "legacy": legacy, **options, **settings}
    if trial_depths is not None:
        params["trial_depths"] = (
            [trial_depths] if np.ndim(trial_depths) == 0 else trial_depths
        )
    layers = partial(_catalog.crust_model, model, below_ground=legacy or is_crh)
    p_model = layers("P") if is_layered(model) else model
    # Bad settings and models fail before the catalog is read.
    _hyp.check_params(p_model=p_model, **(s_model or {"s_model": p_model}), **params)
    inputs = _catalog.collect(
        catalog, stations, weight_thresholds=thresholds, start_from=start_from
    )
    if is_layered(model):
        # Built only when needed, so a model without usable S velocities
        # still locates P-only catalogs.
        has_s = (inputs.picks["phase"] == "S").any()
        s_model = {"s_model": layers("S") if has_s else p_model}
    from_origins = start_from == "catalog" and trial_depths is None
    if from_origins:
        _catalog.trial_model_depths(inputs, p_model, **params)
    out = _hyp.locate(
        **inputs.arrays(),
        **inputs.delays(station_delays),
        **inputs.trials(),
        station_site=inputs.station_site,
        p_model=p_model,
        **s_model,
        **params,
    )
    results, failed = _results(inputs, out, fix_depth, from_origins)
    return output_results(
        catalog, inputs.tables, results, _catalog.PROGRAM, "Hypoinverse", failed
    )


def _reasons(picks: pd.DataFrame, status, stopped_far) -> dict[int, str]:
    """Why each event that was not located wasn't (row: reason), from its
    ``picks`` and the binding's ``status`` and ``stopped_far``."""
    usable = picks[picks["code"] < 4].groupby("event").size()
    channels = picks.groupby("event")["station_row"].nunique()
    out = {}
    for e in np.flatnonzero((status != 0) | stopped_far).tolist():
        n = usable.get(e, 0)
        if status[e] == 0:
            out[e] = "its second closest station is farther than d2far"
        elif status[e] == 1:
            out[e] = "fewer than min_picks picks kept a weight above 0.1"
        elif status[e] == 3:
            out[e] = "the model has no travel time to a station"
        elif status[e] == 4:
            out[e] = "its origin is off the globe or below 1000 km"
        elif n < 4:
            out[e] = "fewer than 4 usable picks"
        elif channels[e] < 3:
            out[e] = "picks on fewer than 3 channels"
        else:
            out[e] = f"of {n} usable picks fewer than 4 kept a weight above 0.1"
    return out


def _results(
    inputs: _catalog.Inputs, out: dict, fix_depth: bool, from_origins: bool
) -> tuple[dict, dict[str, str]]:
    """
    The origin and arrival rows of the located events and why the others were
    not located (id: reason), with one warning about the picks skipped by the
    time window and one about the events not located.
    """
    picks = inputs.picks
    skipped = out["pick_skipped"]
    failed = _reasons(picks[~skipped], out["status"], out["stopped_far"])
    if fix_depth and from_origins:
        no_depth = inputs.events["model_depth"].isna().to_numpy()
        for e in np.flatnonzero(no_depth & (out["status"] == 0)).tolist():
            failed[e] = "it has no depth to hold: give it one or trial_depths"
    located = np.setdiff1d(np.arange(len(inputs.events)), list(failed))
    _warn.warn_events(
        PickSkippedWarning,
        "more than 6 minutes from their event's reference minute left out",
        picks.loc[skipped, "pick_id"],
        noun="pick(s)",
        count=int(skipped.sum()),
    )
    ids = inputs.events["event_id"].to_numpy(dtype=object)
    why = {ids[e]: failed[e] for e in sorted(failed)}
    warn_not_located(why)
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
    new = _catalog.results(
        inputs,
        solutions,
        readings,
        held_depth=np.full(len(located), fix_depth),
        pick_rows=np.flatnonzero(rows),
    )
    return new, why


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
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Anything `seis.core.to_tables()` reads, such as the result of `locate()` or a
        QuakeML file of it.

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
          the mean elevation of up to 5 sites within 100000 m of the start at
          or above ``ielmin``, else the closest station's; of the epicentre
          found instead, for a CRH or CRT model (0 for gradient `CrustModel`
          models, whose depths are below sea level);
        - ``remark``: Hypoinverse's remark, ``" "`` for none, ``"#"`` for a
          convergence problem and ``"-"`` for a depth held or a direction
          that the picks do not resolve;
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
    An event that was not located keeps its input origins and has a comment
    that says why.
    """
    tables = T.to_tables(catalog, read_picks=False)
    origins = tables.origins
    mine = origins["method_id"] == f"smi:local/seis/method/{_catalog.PROGRAM}"
    out = origins[mine.to_numpy()].reset_index(drop=True)
    return out.assign(**_catalog.quality_columns(out["comments"]))
