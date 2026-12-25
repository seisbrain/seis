"""Dispersion of surface waves: the public functions of `seis.surface`."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pandas as pd

import seis.warnings as sw
from seis._patch import Patch
from seis._seis import surface as _surface
from seis.citations import cite
from seis.core import _warn
from seis.core._checks import (
    each,
    in_order,
    not_negative,
    numbers,
    positive,
    velocity_uncertainty,
)
from seis.core._params import Defaults, check_settings, takes_settings
from seis.core.velocity import _layer_table, layered_model
from seis.surface import _inversion, _measurement, _picking

SETTINGS = Defaults(
    {
        "alpha": 50.0,
        "min_wavelengths": 3.0,
        "source_phase": np.pi / 4,
        "spherical": _surface.DEFAULTS["spherical"],
        "max_iterations": 100,
    }
)
"""
The ``settings`` of the functions and their defaults. Give only those that you
change. Their docstrings say what each one does.
"""

#: The settings of the functions; `dispersion()` and `sensitivity()` share theirs.
_DISPERSION = SETTINGS.part(["spherical"])
_INVERT = SETTINGS.part(["spherical", "max_iterations"])
_MEASURE = SETTINGS.part(["alpha", "min_wavelengths", "source_phase"])
_ENERGY = SETTINGS.part(["alpha"])

_COLUMNS = ("depth", "vp", "vs", "density")


def _settings(settings, known) -> SimpleNamespace:
    """`SETTINGS` with those given, of the ``known`` ones."""
    return SimpleNamespace(**SETTINGS | check_settings(settings, known))


def _points(guide) -> np.ndarray:
    """The points of a ``guide``, a row (period, velocity) for each."""
    points = np.atleast_2d(np.asarray(guide, dtype=np.float64))
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("guide: must be a point (period, velocity) or a list of them")
    each("guide", points, (points > 0) & (points < np.inf), "must be positive")
    return points


def _check_wave(wave) -> None:
    if wave not in _measurement.COMPONENTS:
        raise ValueError(f"wave: must be 'rayleigh' or 'love', got {wave!r}")


def _left_out(total: int, reasons: Mapping[str, int]) -> None:
    """A warning of why, if none of the ``total`` periods has a velocity."""
    if 0 < total == sum(reasons.values()):
        why = "; ".join(f"{n} {reason}" for reason, n in reasons.items() if n)
        _warn.warn(
            sw.DataSkippedWarning, f"none of {total} periods has a velocity: {why}"
        )


def _compute(function, velocity_model, periods, wave, n_modes, settings):
    """The table of what the binding's ``function`` returns, whose arrays are
    by mode and period, and the derivatives by layer too."""
    chosen = _settings(settings, _DISPERSION)
    _check_wave(wave)
    given = dict(wave=wave, n_modes=n_modes, spherical=chosen.spherical)
    _surface.check_params(**given)
    table = _layer_table(velocity_model, _COLUMNS, program="seis.surface")
    columns = [table[c].to_numpy() for c in _COLUMNS]
    periods = np.atleast_1d(np.asarray(periods, dtype=np.float64))
    return _mode_table(function(*columns, periods, **given), periods, columns[0], wave)


def _mode_table(values, periods, depth, wave: str) -> pd.DataFrame:
    """The table of `dispersion()` or `sensitivity()` of velocities by mode
    and period and of their derivatives, which are by layer too."""
    of = [k.removesuffix("_velocity") for k in values if k.endswith("_velocity")]
    to = [k.removeprefix("dphase_d") for k in values if k.startswith("dphase_d")]
    velocity = np.stack([values[f"{k}_velocity"] for k in of])
    shape = (*velocity.shape, len(depth)) if to else velocity.shape
    which, mode, period, *layer = (i.ravel() for i in np.indices(shape))
    waves, types = (pd.array(x, dtype="str") for x in ([wave], of))
    columns = {
        "wave": waves[np.zeros_like(which)],
        "velocity_type": types[which],
        "mode": mode.copy(),  # (a view keeps all the indices)
        "period": periods[period],
    }
    if to:
        columns["depth"] = depth[layer[0]]
    columns["velocity"] = np.repeat(velocity, len(depth) if to else 1)
    for name in to:
        parts = [values[f"d{k}_d{name}"].ravel() for k in of]
        columns[f"dvelocity_d{name}"] = np.concatenate(parts)
    return pd.DataFrame(columns, copy=False)


@cite(
    "herrmann2013cps", "haskell1953", "dunkin1965", "wittrick1971",
    "schwab1972", "biswas1972",
)  # fmt: skip
@takes_settings(_DISPERSION)
def dispersion(
    velocity_model,
    periods,
    *,
    wave: str = "rayleigh",
    n_modes: int = 1,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    The phase and group velocities of the surface waves of a layered model.

    Parameters
    ----------
    velocity_model : pandas.DataFrame, str or PathLike
        Layers over a half-space, with densities: a 1D model
        (`seis.core.velocity.layered_model()` with ``density=``), a table with a
        row per layer (``depth`` of its top in m, ``vp`` and ``vs`` in m/s,
        ``density`` in kg/m³), or the path of a file of either. The first layer
        may be water, with a ``vs`` of 0.
    periods : array_like of float
        Periods (s), in any order.
    wave : str, default "rayleigh"
        ``"rayleigh"`` or ``"love"``.
    n_modes : int, default 1
        How many modes to compute, from the fundamental (mode 0) up.
    settings : dict, optional
        The rarely used parameter:

        - ``spherical``, default False: Whether the layers are those of a sphere of
          6371 km, not of a flat earth.

    Returns
    -------
    pandas.DataFrame
        A row for each ``velocity`` (m/s): of a ``wave``, a ``velocity_type``
        (``"phase"`` or ``"group"``), a ``mode`` and a ``period`` (s). It is NaN
        where the model has no such mode, as higher modes have none at long
        periods.

    Examples
    --------
    ```python
    import numpy as np
    from seis import surface
    from seis.core import velocity

    model = velocity.layered_model(
        [0.0, 10000.0, 35000.0],
        [5800.0, 6600.0, 8000.0],
        [3400.0, 3800.0, 4500.0],
        density=[2700.0, 2900.0, 3300.0],
    )
    waves = surface.dispersion(model, np.arange(5.0, 60.0), n_modes=2)
    waves.query("velocity_type == 'group' and mode == 0")
    ```

    More in the [guide](../user-guide/surface.qmd).
    """
    function = _surface.dispersion
    return _compute(function, velocity_model, periods, wave, n_modes, settings)


@cite(
    "herrmann2013cps", "haskell1953", "dunkin1965", "wittrick1971",
    "schwab1972", "biswas1972", "novotny1970", "rodi1975", "cercato2007",
)  # fmt: skip
@takes_settings(_DISPERSION)
def sensitivity(
    velocity_model,
    periods,
    *,
    wave: str = "rayleigh",
    n_modes: int = 1,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    How the velocities of the surface waves depend on each layer.

    Parameters
    ----------
    velocity_model : pandas.DataFrame, str or PathLike
        The layers, as for `dispersion()`.
    periods : array_like of float
        Periods (s), in any order.
    wave : str, default "rayleigh"
        ``"rayleigh"`` or ``"love"``.
    n_modes : int, default 1
        How many modes to compute, from the fundamental (mode 0) up.
    settings : dict, optional
        The rarely used parameter:

        - ``spherical``, default False: Whether the layers are those of a sphere of
          6371 km, not of a flat earth.

    Returns
    -------
    pandas.DataFrame
        The columns of `dispersion()`, with a row for each velocity and layer:
        ``depth`` is the top of the layer (m), and ``dvelocity_dvp``,
        ``dvelocity_dvs``, ``dvelocity_ddensity`` (m/s per kg/m³) and
        ``dvelocity_dthickness`` (m/s per m, the layers below moving with it; 0
        for the half-space) are the partial derivatives of ``velocity`` to the
        properties of that layer.

    Examples
    --------
    The change of the phase velocities for S velocities 1 % higher:

    ```python
    from seis import surface
    from seis.core import velocity

    model = velocity.layered_model(
        [0.0, 10000.0, 35000.0],
        [5800.0, 6600.0, 8000.0],
        [3400.0, 3800.0, 4500.0],
        density=[2700.0, 2900.0, 3300.0],
    )
    s = surface.sensitivity(model, [10.0, 20.0, 40.0]).merge(model, on="depth")
    s["change"] = s.dvelocity_dvs * 0.01 * s.vs
    s.groupby(["velocity_type", "mode", "period"])["change"].sum()
    ```

    More in the [guide](../user-guide/surface.qmd#see-which-depths-a-period-samples).
    """
    function = _surface.sensitivity
    return _compute(function, velocity_model, periods, wave, n_modes, settings)


class DispersionInversion(NamedTuple):
    """What `invert_dispersion()` finds."""

    #: The layers with the new velocities.
    model: pd.DataFrame
    #: The curves with the velocities of that model.
    fit: pd.DataFrame


@cite("herrmann2013cps", "herrmann2002inversion", "valentine2020", "brocher2005")
@takes_settings(_INVERT)
def invert_dispersion(
    curves: pd.DataFrame,
    velocity_model,
    *,
    vs_uncertainty: float | np.ndarray | None = None,
    smoothing_length: float | None = None,
    vp_rule: str = "brocher",
    settings: Mapping | None = None,
) -> DispersionInversion:
    """
    The S velocities of the layers that explain measured dispersion curves.

    The layers keep their depths. The answer is the model that best fits both
    the curves and the start model, as far as the uncertainties of each ask.

    Parameters
    ----------
    curves : pandas.DataFrame
        A row per measured velocity, as `measure_dispersion()` and
        `pick_dispersion()` give them: ``wave`` (``"rayleigh"`` or ``"love"``),
        ``velocity_type`` (``"phase"`` or ``"group"``), ``period`` (s),
        ``velocity`` (m/s), ``uncertainty`` (m/s, one standard deviation) and
        ``mode`` (0, the fundamental, without the column).
    velocity_model : pandas.DataFrame, str or PathLike
        The layers to start from, with densities, as for `dispersion()` but
        without water on top. Make the first layer about a quarter of the
        shortest wavelength thick.
    vs_uncertainty : float or array_like, optional
        How wrong the S velocities of the start model may be: one standard
        deviation (m/s), for all layers or one for each. 0 holds a layer fixed.
        The default is 0.4 of its S velocity.
    smoothing_length : float, optional
        Over what depth (m) those errors stay alike. Jumps of the start model
        stay, as only its change is smooth. The default is 1/40 of the longest
        wave in ``curves``: give it when you compare inversions of different ones.
    vp_rule : str, default "brocher"
        ``"brocher"`` changes P velocity and density with the S velocity, as in
        the rocks of the crust (Brocher, 2005). ``"fixed"`` keeps those of the
        start model, as suits soft ground below the water table.
    settings : dict, optional
        The rarely used parameters, only those you change:

        - ``spherical``, default False: Whether the layers are those of a sphere of
          6371 km, not of a flat earth.
        - ``max_iterations``, default 100: Steps of the search for the model before
          it gives up, with a ``PoorFitWarning``.

    Returns
    -------
    model : pandas.DataFrame
        The layers with the new ``vp``, ``vs`` and ``density``, ready for every
        program that takes a velocity model, and with ``vs_uncertainty`` (m/s, one
        standard deviation), ``vs_resolution``, ``resolution``, ``start_vs`` and
        ``start_vs_uncertainty``. The attrs are the ``rms_misfit`` in
        uncertainties, whether the search ``converged``, its ``iterations`` and the
        ``smoothing_length``.
    fit : pandas.DataFrame
        ``curves`` with ``predicted``, the velocity of the model, and
        ``residual``, observed minus predicted (m/s); NaN where the model has
        no such mode.

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd
    from seis import surface
    from seis.core import velocity

    curves = pd.DataFrame({"period": [5, 15, 40], "velocity": [3010, 3360, 3930]})
    curves = curves.assign(wave="rayleigh", velocity_type="phase", uncertainty=30.0)
    vs = np.linspace(3200.0, 4400.0, 16)
    vp = velocity.vp_from_vs(vs)
    density = velocity.density_from_vp(vp)
    start = velocity.layered_model(np.arange(16) * 3e3, vp, vs, density=density)
    model = surface.invert_dispersion(curves, start).model
    ```

    More in the
    [guide](../user-guide/surface.qmd#find-s-velocities-from-measured-curves).
    """
    chosen = _settings(settings, _INVERT)
    data = _inversion.check_curves(curves)
    table = _layer_table(velocity_model, _COLUMNS, program="seis.surface")
    dispersion(  # (checks the model)
        table, data["period"][:1], settings={"spherical": chosen.spherical}
    )
    top, _, vs, _ = layers = [table[c].to_numpy() for c in _COLUMNS]
    if not (vs > 0).all():
        raise ValueError("velocity_model: vs must be positive, so no water on top")
    if vs_uncertainty is None:
        vs_uncertainty = 0.4 * vs
    doubt = velocity_uncertainty("vs_uncertainty", vs_uncertainty, len(vs))
    if smoothing_length is None:
        smoothing_length = (data["velocity"] * data["period"]).max() / 40.0
    smoothing_length = positive("smoothing_length", smoothing_length)
    most = chosen.max_iterations
    if not isinstance(most, int | np.integer) or most is True or most < 1:
        raise ValueError("max_iterations: must be a whole number of at least 1")
    if vp_rule not in ("brocher", "fixed"):
        raise ValueError(f"vp_rule: must be 'brocher' or 'fixed', got {vp_rule!r}")

    factor = _inversion.prior_factor(top, doubt / vs, smoothing_length)
    out = _inversion.invert(layers, data, factor, vp_rule, chosen.spherical, most)
    missing = np.isnan(out.predicted).sum()
    if missing:
        what = f"{missing} of {len(curves)} velocities left out: no such mode there"
        _warn.warn(sw.DataSkippedWarning, what)
    misfit = float(np.sqrt(np.nanmean(out.residual**2)))
    if misfit > 1.2:
        what = f"the misfit is {misfit:.2f} times the uncertainties of the data"
        _warn.warn(sw.PoorFitWarning, f"{what}: do not rely on vs_uncertainty")
    if not out.converged:
        _warn.search_stopped(
            "model", "a start model with a faster half-space, or more max_iterations"
        )
    if vp_rule == "brocher" and out.vs[doubt > 0].max(initial=0.0) > 5000.0:
        what = "vs above 5000 m/s, where vp_rule='brocher' is far out of its range"
        _warn.warn(sw.RiskySettingWarning, what)
    # (of ln Vs, as the inversion has them; a layer held fixed has 0 of both)
    before = np.where(doubt > 0, doubt / vs, 1.0)
    left = np.where(doubt > 0, (out.uncertainty / out.vs / before) ** 2, 1.0)
    out.resolution.flags.writeable = False
    model = layered_model(top, out.vp, out.vs, density=out.density).assign(
        vs_uncertainty=out.uncertainty,
        vs_resolution=1.0 - left,
        start_vs=vs,
        start_vs_uncertainty=doubt,
        resolution=list(out.resolution),
    )
    model.attrs |= dict(
        smoothing_length=smoothing_length,
        rms_misfit=misfit,
        iterations=out.iterations,
        converged=bool(out.converged),
    )
    residual = data["velocity"] - out.predicted
    fit = curves.assign(predicted=out.predicted, residual=residual)
    return DispersionInversion(model, fit)


def _find(waveforms, periods, velocities, wave, alpha, sources) -> SimpleNamespace:
    """The records of the ``sources``, with the checked ``periods`` and ``wave``
    to filter them with."""
    periods = numbers("periods", periods)
    _check_wave(wave)
    if not 10.0 <= alpha < np.inf:
        raise ValueError(f"alpha: must be finite and at least 10, got {alpha}")
    table, lanes = _measurement.find_records(waveforms, wave, velocities, **sources)
    if len(table):
        step = 1.0 / float(lanes.rate[table["lane"]].min())
        shortest = _measurement.shortest_period(step, alpha)
        if periods.min() < shortest:
            raise ValueError(
                f"periods: records with a sample every {step:g} s can be measured "
                f"from {shortest:.3g} s, not at {periods.min():g} s"
            )
    return SimpleNamespace(table=table, lanes=lanes, periods=periods)


def _filtered(found, periods, velocities, alpha):
    """Each record of ``found`` through the filters; those with samples that
    are not finite are left out, with a warning."""
    broken = []
    for record in found.table.itertuples():
        waves = _measurement.filtered(found.lanes, record, periods, velocities, alpha)
        if waves is None:
            broken.append(record.seed_id)
        else:
            yield record, waves
    _warn.warn_events(
        sw.MissingWaveformWarning,
        "with samples that are NaN or infinite left out",
        broken,
        noun="record(s)",
        count=len(broken),
    )


@cite(
    "aki1957", "dziewonski1969", "herrmann1973", "levshin1992", "bensen2007", "lin2008"
)
@takes_settings(_MEASURE)
def measure_dispersion(
    waveforms,
    periods,
    *,
    catalog=None,
    stations=None,
    distance: float | np.ndarray | None = None,
    wave: str = "rayleigh",
    velocity_model=None,
    guide: tuple[float, float] | None = None,
    min_snr: float = 5.0,
    velocity_min: float = 2000.0,
    velocity_max: float = 5000.0,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    The dispersion curve of the surface wave in each record.

    Measures the group velocity of the fundamental mode at each period, from
    earthquakes or from correlations of noise, and for correlations the phase
    velocity too. The result is what `invert_dispersion()` takes.

    Parameters
    ----------
    waveforms : Patch, Spool or anything `seis.spool()` reads
        Records of earthquakes, for ``catalog`` and ``stations``, or correlations
        of the noise at two stations, as `Patch.correlate()` gives them. Take the
        instrument's response out first, as it delays the waves.
    periods : array_like of float
        The periods (s) to measure at.
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame, optional
        The earthquakes: each record is measured for every event whose surface
        waves it holds. Not for correlations.
    stations : path, Inventory or pandas.DataFrame, optional
        Where the channels are, for earthquakes and for correlations, which name
        their two stations.
    distance : float or array_like, optional
        For correlations, in place of ``stations``: how far the two are apart (m),
        one number for all or one for each channel of ``waveforms``.
    wave : str, default "rayleigh"
        ``"rayleigh"``, measured on the vertical channels (Z), or ``"love"``,
        on the transverse ones (T), which `seis.waveform.rotate()` makes for
        the azimuth of each event. Other channels are left out.
    velocity_model : pandas.DataFrame, str or PathLike, optional
        For correlations: layers as for `dispersion()`, to measure phase
        velocities with. A record tells them up to a whole number of cycles,
        which the model decides.
    guide : tuple of float, optional
        A point (period in s, velocity in m/s) that the curve passes, where the
        strongest wave at the longest period is another one.
    min_snr : float, default 5.0
        The least signal-to-noise ratio: the wave's largest envelope over the
        standard deviation of the noise after it. With 0 every wave is measured,
        also in records too short to tell the noise.
    velocity_min, velocity_max : float, default 2000.0 and 5000.0
        The least and the largest group velocity (m/s) to search. A record must
        hold the arrivals of both, and after them 14 times the longest period
        more, to tell the noise.
    settings : dict, optional
        The rarely used parameters, only those you change, such as
        ``{"min_wavelengths": 2.0}``:

        - ``alpha``, default 50: How narrow the filters are: a larger one separates
          periods better, and waves in time worse.
        - ``min_wavelengths``, default 3: Periods with a smaller ``n_wavelengths``
          have no velocity. That is the arrival time in periods, in the crust some
          10 % more than the distance in wavelengths.
        - ``source_phase``, default π/4: The phase (rad) that the source gives the
          waves of a correlation: π/4 for noise from everywhere, 0 for one in line
          with the stations.

    Returns
    -------
    pandas.DataFrame
        A row for each ``velocity`` (m/s) with its ``uncertainty`` (m/s, one
        standard deviation): ``record`` (the number of the channel and event, the
        same in `dispersion_energy()`), ``event_id``, ``source_seed_id``,
        ``seed_id``, ``wave``, ``velocity_type`` (``"group"`` or ``"phase"``),
        ``mode`` (0), ``period`` (s), ``distance`` (m), ``snr`` (NaN with a
        ``min_snr`` of 0 where the record is too short to tell the noise),
        ``n_wavelengths`` (the arrival time in periods, in the crust some 10 % more
        than the distance in wavelengths), ``cycles_from_reference`` (how many
        cycles a phase velocity is from that of ``velocity_model``) and
        ``cycles_settled`` (False for phase velocities that may be off by whole
        cycles). A period that can't be measured has no row, and a warning says why
        if none can.

    Examples
    --------
    ```python
    import numpy as np
    from seis import surface

    periods = np.geomspace(5.0, 40.0, 12)
    curves = surface.measure_dispersion(
        records, periods, catalog=catalog, stations=inventory
    )
    curves[["seed_id", "period", "velocity", "uncertainty", "snr"]]
    ```

    More in the [guide](../user-guide/surface.qmd#measure-curves-from-earthquakes).
    """
    options = _settings(settings, _MEASURE)
    if velocity_model is None and options.source_phase != SETTINGS["source_phase"]:
        raise ValueError(
            "settings: 'source_phase' has no effect without velocity_model"
        )
    not_negative("min_wavelengths", options.min_wavelengths)
    if not np.isfinite(options.source_phase):
        raise ValueError(f"source_phase: must be finite, got {options.source_phase}")
    options.min_snr = not_negative("min_snr", min_snr)
    velocities = in_order(
        "velocity",
        positive("velocity_min", velocity_min),
        positive("velocity_max", velocity_max),
    )
    options.guide = None if guide is None else _points(guide)
    if options.guide is not None and len(options.guide) != 1:
        raise ValueError("guide: must be one point (period, velocity)")
    sources = dict(catalog=catalog, stations=stations, distance=distance)
    found = _find(waveforms, periods, velocities, wave, options.alpha, sources)
    asked = found.periods
    if options.guide is not None and not (
        asked.min() <= options.guide[0, 0] <= asked.max()
    ):
        raise ValueError("guide: its period must be within periods")
    lags = bool(found.lanes.lag.all())  # (also without a record)
    options.source_error = 0.0 if lags else _measurement.SOURCE_ERROR
    # noise from everywhere gives J0(kr), but Love waves on T J0 - J2, 1 / kr ahead
    options.ahead = float(wave == "love" and options.source_phase != 0)
    reference = None
    if velocity_model is not None:
        if not lags:
            raise ValueError(
                "velocity_model: phase velocities are measured from correlations "
                "only, as an earthquake's own phase is not known"
            )
        layers = _layer_table(velocity_model, _COLUMNS, program="seis.surface")
        rows = sensitivity(layers, asked, wave=wave)
        if rows["velocity"].isna().any():
            raise ValueError(f"velocity_model: has no {wave} wave")
        rows = rows[rows["velocity_type"] == "phase"]
        reference = _measurement.reference(layers, rows)

    filters = _measurement.centres(asked, options.alpha)
    curves, unsettled = [], []
    for record, waves in _filtered(found, filters, velocities, options.alpha):
        curve = _measurement.measure(
            waves, filters, asked, record.distance, options, reference
        )
        curve.record = record.Index
        curves.append(curve)
        if not curve.settled:
            unsettled.append(f"{record.source_seed_id} {record.seed_id}".strip())
    table = _measurement.result(found.table, wave, asked, curves)
    left = np.array([curve.why for curve in curves])
    _left_out(
        left.size,
        {text: int((left == why).sum()) for why, text in _measurement.REASONS.items()},
    )
    _warn.warn_events(
        sw.RiskySettingWarning,
        "whose phase velocities may be off by whole cycles, as velocity_model does not "
        "settle their number (cycles_settled is False; longer periods, a nearer pair "
        "of stations or a better model would settle it)",
        unsettled,
        noun="curve(s)",
        count=len(unsettled),
    )
    if not lags:
        _warn.warn_events(
            sw.PoorFitWarning,
            "whose wave is measured for two events; keep only the rows of the one it "
            "is from",
            _measurement.shared_waves(found.table, table),
            noun="record(s)",
        )
    return table


@cite("dziewonski1969", "herrmann1973")
@takes_settings(_ENERGY)
def dispersion_energy(
    waveforms,
    periods,
    velocities,
    *,
    catalog=None,
    stations=None,
    distance: float | np.ndarray | None = None,
    wave: str = "rayleigh",
    settings: Mapping | None = None,
) -> Patch:
    """
    How large each record is at each period and group velocity.

    `measure_dispersion()` follows a ridge of it: draw both to see whether that
    is the right one.

    Parameters
    ----------
    waveforms : Patch, Spool or anything `seis.spool()` reads
        The records or correlations, as for `measure_dispersion()`.
    periods : array_like of float
        The periods (s) of the filters.
    velocities : array_like of float
        The group velocities (m/s), increasing.
    catalog, stations
        The earthquakes and the channels, as for `measure_dispersion()`.
    distance : float or array_like, optional
        For correlations, in place of ``stations``: how far the two are apart (m).
    wave : str, default "rayleigh"
        ``"rayleigh"`` or ``"love"``.
    settings : dict, optional
        The rarely used parameter:

        - ``alpha``, default 50: How narrow the filters are: a larger one separates
          periods better, and waves in time worse.

    Returns
    -------
    seis.Patch
        The envelopes of the filtered records on ``(record, period,
        velocity)``, in the unit of the records, with ``event_id``,
        ``source_seed_id``, ``seed_id`` and ``distance`` (m) for each record.

    Examples
    --------
    ```python
    import numpy as np
    from seis import surface

    energy = surface.dispersion_energy(
        records,
        np.geomspace(5.0, 40.0, 60),
        np.arange(2000.0, 5000.0, 20.0),
        catalog=catalog,
        stations=inventory,
    )
    ridge = energy.data[0] / energy.data[0].max(axis=1, keepdims=True)
    ```

    More in the [guide](../user-guide/surface.qmd#measure-curves-from-earthquakes).
    """
    alpha = _settings(settings, _ENERGY).alpha
    velocities = numbers("velocities", velocities)
    if len(velocities) < 2 or (np.diff(velocities) <= 0).any():
        raise ValueError("velocities: must be two or more, increasing")
    sources = dict(catalog=catalog, stations=stations, distance=distance)
    ends = velocities[0], velocities[-1]
    found = _find(waveforms, periods, ends, wave, alpha, sources)
    order = np.argsort(found.periods, kind="stable")
    periods = found.periods[order]
    kept, data = [], []
    for record, waves in _filtered(found, periods, ends, alpha):
        time = record.distance / velocities
        data.append([np.interp(time, waves.time, np.abs(z)) for z in waves.samples])
        kept.append(record.Index)
    table = found.table.loc[kept]
    names = ("event_id", "source_seed_id", "seed_id", "distance")
    return Patch(
        np.reshape(data, (len(kept), len(periods), len(velocities))),
        {
            "record": np.array(kept, dtype=np.int64),
            "period": periods,
            "velocity": velocities,
            **{k: ("record", table[k].to_numpy()) for k in names},
        },
        ("record", "period", "velocity"),
        {"category": "dispersion", "velocity_type": "group", "wave": wave},
    )


@cite("park1998")
def pick_dispersion(
    image,
    *,
    guide=None,
    min_height: float = 0.5,
    wavelength_min: float | None = None,
    wavelength_max: float | None = None,
) -> pd.DataFrame:
    """
    The dispersion curve along the strongest ridge of an image.

    Follows the peaks of the image from period to period. The result is what
    `invert_dispersion()` takes. Draw the curve on the image before you use it.

    Parameters
    ----------
    image : Patch, Spool or anything `seis.spool()` reads
        Velocity against frequency or period, as `Patch.dispersion_phase_shift()`
        and `dispersion_energy()` make it, in m/s, Hz and s where it states no
        units. Other dimensions, such as shots, and the patches of a spool are
        repeats: their mean is picked.
    guide : array_like, optional
        A point (period in s, velocity in m/s) that the curve passes, or a list
        of them, for another ridge than the strongest, such as that of a higher
        mode.
    min_height : float, default 0.5
        Leave out peaks lower than this, before they are followed. Waves of many
        sources at once, such as traffic, and higher modes need less.
    wavelength_min, wavelength_max : float, optional
        The least and the largest wavelength (m) to pick. The defaults are twice
        the spacing of the line and a third of its length, where the image states
        them.

    Returns
    -------
    pandas.DataFrame
        A row for each period with a velocity: ``wave`` and ``velocity_type`` as
        the image states them, else ``"rayleigh"`` and ``"phase"``, ``mode`` (0:
        name another with ``curve.assign(mode=1)``), ``period`` (s), ``velocity``
        (m/s), ``uncertainty`` (m/s, one standard deviation), ``height`` (that of
        the peak: how well the channels agree, 1 at best) and ``n_wavelengths``
        (the length of the line in wavelengths). A period without a peak on the
        curve has no row. A warning says why if none has one, and another if a
        second curve is at least half as high.

    Examples
    --------
    ```python
    import numpy as np
    from seis import surface

    image = shots.dispersion_phase_shift(
        np.arange(100.0, 700.0, 2.0), approx_freq=(5.0, 50.0)
    )
    curve = surface.pick_dispersion(image)
    ```

    More in the [guide](../user-guide/surface.qmd#measure-curves-along-a-line).
    """
    guide = None if guide is None else _points(guide)
    images = _picking.read(image)
    if images is None:
        _warn.if_none((), "image: holds no patches", sw.MissingWaveformWarning)
        return pd.DataFrame(columns=list(_picking.COLUMNS)).astype(_picking.COLUMNS)
    shortest = _picking.SHORTEST * images.spacing
    longest = _picking.LONGEST * images.length
    if wavelength_min is not None:
        shortest = positive("wavelength_min", wavelength_min)
    if wavelength_max is not None:
        longest = positive("wavelength_max", wavelength_max)
    if shortest >= longest and not (wavelength_min is wavelength_max is None):
        raise ValueError(
            f"wavelength_min: must be below wavelength_max, got {shortest:g} and "
            f"{longest:g}"
        )
    options = SimpleNamespace(
        guide=guide,
        min_height=not_negative("min_height", min_height),
        shortest=shortest,
        longest=longest,
    )
    found = _picking.pick(images, options)
    table = found.table
    names = {"wave": images.wave or "rayleigh"}
    names["velocity_type"] = images.velocity_type or "phase"
    for at, (name, value) in enumerate(names.items()):
        table.insert(at, name, pd.Series(value, index=table.index, dtype="str"))
    table.insert(2, "mode", 0)
    _left_out(
        len(found.why),
        {
            text.format(**vars(options)): int((found.why == why).sum())
            for why, text in _picking.REASONS.items()
        },
    )
    _warn.warn_events(
        sw.PoorFitWarning,
        f"of guide that no ridge above min_height, {min_height:g}, passes",
        [f"({period:.3g} s, {velocity:.4g} m/s)" for period, velocity in found.lost],
        noun="point(s)",
    )
    _warn.warn_events(
        sw.PoorFitWarning,
        "at which the image has too few velocities for the width of its peaks",
        [f"{period:.3g} s" for period in table["period"][found.coarse]],
        noun="period(s)",
    )
    if found.rival:
        period, velocity = found.rival
        _warn.warn(
            sw.PoorFitWarning,
            f"another curve, at {velocity:.4g} m/s and {period:.3g} s, is at least "
            "half as high: draw the image, and say with guide which of them to take",
        )
    return table
