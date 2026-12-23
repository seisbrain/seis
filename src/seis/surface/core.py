"""Dispersion of surface waves: the public functions of `seis.surface`."""

from __future__ import annotations

from types import MappingProxyType, SimpleNamespace

import numpy as np
import pandas as pd

import seis.warnings as sw
from seis._patch import Patch
from seis._seis import surface as _surface
from seis.citations import cite
from seis.core import _warn
from seis.core._checks import not_negative, numbers, one_or_each, positive
from seis.core._params import Defaults
from seis.core.velocity import _layer_table, layered_model
from seis.surface import _inversion, _measurement, _picking

DEFAULTS = Defaults(
    {
        **_surface.DEFAULTS,
        "min_velocity": 2000.0,
        "max_velocity": 5000.0,
        "alpha": 50.0,
        "min_snr": 5.0,
        "min_wavelengths": 3.0,
        "source_phase": np.pi / 4,
        "vs_uncertainty": None,
        "smoothing_length": None,
        "vp_rule": "brocher",
        "max_iterations": 100,
    }
)
"""
Defaults of the keywords left ``None`` (read-only): ``wave``, ``n_modes``
and ``spherical`` of all functions, the others of `measure_dispersion()` and
`invert_dispersion()`. Those that are None here (``vs_uncertainty`` and
``smoothing_length``) come from the start model and the curves.
"""

LIMITS = MappingProxyType(dict(_surface.LIMITS))
"""
Largest inputs of a call (read-only; more are a ValueError): ``max_layers``,
``max_values`` (of one output array), and the thickness of the model at each
period: ``max_half_waves`` (half vertical wavelengths of its S waves, about
the number of its modes) and ``max_radians`` (radians of its slowest wave).
"""

_COLUMNS = ("depth", "vp", "vs", "density")


def _compute(function, velocity_model, periods, keywords) -> pd.DataFrame:
    """The table of what the binding's ``function`` returns, whose arrays are
    by mode and period, and the derivatives by layer too."""
    _surface.check_params(**keywords)
    table = _layer_table(velocity_model, _COLUMNS, program="seis.surface")
    columns = [table[c].to_numpy() for c in _COLUMNS]
    periods = np.atleast_1d(np.asarray(periods, dtype=np.float64))
    values = function(*columns, periods, **keywords)
    used = {k: DEFAULTS.value(k, keywords.get(k)) for k in ("wave", "spherical")}
    return _mode_table(values, periods, columns[0], **used)


def _mode_table(values, periods, depth, *, wave, spherical) -> pd.DataFrame:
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
    out = pd.DataFrame(columns, copy=False)
    out.attrs["spherical"] = spherical
    return out


@cite(
    "herrmann2013cps", "haskell1953", "dunkin1965", "wittrick1971",
    "schwab1972", "biswas1972",
)  # fmt: skip
def dispersion(
    velocity_model,
    periods,
    *,
    wave: str | None = None,
    n_modes: int | None = None,
    spherical: bool | None = None,
) -> pd.DataFrame:
    """
    The phase and group velocities of the surface waves of a layered model.

    Parameters
    ----------
    velocity_model : pandas.DataFrame or path
        Layers over a half-space, with densities: a 1D model
        (`seis.core.velocity.layered_model()` with ``density=``), a table
        with a row per layer (``depth`` or ``top`` of the layer in m, ``vp``
        and ``vs`` in m/s, ``density`` in kg/m³), or a file of either
        (`seis.io.read_velocity_model()`). The first top is the surface.
        Water is a first layer with a ``vs`` of 0, in a table of your own
        (`layered_model()` refuses it).
    periods : array_like of float
        Periods (s), in any order.
    wave : str, default "rayleigh"
        ``"rayleigh"`` or ``"love"``.
    n_modes : int, default 1
        How many modes to compute, from the fundamental (mode 0) up.
    spherical : bool, default False
        Whether the layers are shells of a sphere of 6371 km instead of flat
        (the earth flattening of Schwab and Knopoff, 1972, and Biswas, 1972).
        It changes the velocities by about 1 % at 50 s. Cut layers thicker
        than 50 km, as each is flattened as one.

    Returns
    -------
    pandas.DataFrame
        A row for each velocity: ``wave``, ``velocity_type`` (``"phase"`` or
        ``"group"``), ``mode`` (0 is the fundamental), ``period`` (s) and
        ``velocity`` (m/s), NaN where the model has no such mode, as higher
        modes have none at long periods. The rows go by velocity type, mode
        and period, the periods in the order given. The attr is
        ``spherical``. Without the rows of NaN (``dropna()``), and with a
        column ``uncertainty``, it is what `invert_dispersion()` takes.

    Raises
    ------
    ValueError
        If the model has no densities, a value is not valid, water is not the
        first layer, or an input is beyond `LIMITS`, as a model that is
        thousands of wavelengths thick at a short period.

    Notes
    -----
    The model is elastic: attenuation, which changes the velocities a little
    with the period, is not taken into account.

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
    """
    keywords = DEFAULTS.collect(locals(), _surface.DEFAULTS)
    return _compute(_surface.dispersion, velocity_model, periods, keywords)


@cite(
    "herrmann2013cps", "haskell1953", "dunkin1965", "wittrick1971",
    "schwab1972", "biswas1972", "novotny1970", "rodi1975", "cercato2007",
)  # fmt: skip
def sensitivity(
    velocity_model,
    periods,
    *,
    wave: str | None = None,
    n_modes: int | None = None,
    spherical: bool | None = None,
) -> pd.DataFrame:
    """
    How the velocities of the surface waves depend on each layer.

    Parameters
    ----------
    velocity_model : pandas.DataFrame or path
        The layers, as for `dispersion()`.
    periods : array_like of float
        Periods (s), in any order.
    wave : str, default "rayleigh"
        ``"rayleigh"`` or ``"love"``.
    n_modes : int, default 1
        How many modes to compute, from the fundamental (mode 0) up.
    spherical : bool, default False
        Whether the layers are shells of a sphere, as for `dispersion()`.

    Returns
    -------
    pandas.DataFrame
        The columns of `dispersion()`, with a row for each velocity and layer:
        ``depth`` is the top of the layer (m), and ``dvelocity_dvp``,
        ``dvelocity_dvs``, ``dvelocity_ddensity`` (m/s per kg/m³) and
        ``dvelocity_dthickness`` (m/s per m, the layers below moving with it;
        0 for the half-space) are the partial derivatives of ``velocity`` to
        the properties of that layer. They are NaN where the model has no such
        mode.

    Raises
    ------
    ValueError
        As `dispersion()`.

    Notes
    -----
    Each derivative is that of one property of one layer, the others kept. A
    thick layer has a larger one than a thin layer at the same depth: divide
    by the thickness to compare them, or to draw a sensitivity kernel.

    The derivatives of the group velocity lose digits in a model that is very
    thick for the period. They are good to about 1e-7 of the largest at 1000
    wavelengths and to 1e-5 at the limit, about 16,000 wavelengths
    (``LIMITS["max_radians"]``), or to a few percent there where ``vp`` is
    less than 1.4 ``vs``.

    Examples
    --------
    The change of the phase velocities for S velocities 1 % higher:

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
    s = surface.sensitivity(model, [10.0, 20.0, 40.0]).merge(model, on="depth")
    s["change"] = s.dvelocity_dvs * 0.01 * s.vs
    s.groupby(["velocity_type", "mode", "period"])["change"].sum()
    ```
    """
    keywords = DEFAULTS.collect(locals(), _surface.DEFAULTS)
    return _compute(_surface.sensitivity, velocity_model, periods, keywords)


@cite("herrmann2013cps", "herrmann2002inversion", "valentine2020", "brocher2005")
def invert_dispersion(
    curves: pd.DataFrame,
    velocity_model,
    *,
    vs_uncertainty=None,
    smoothing_length: float | None = None,
    vp_rule: str | None = None,
    spherical: bool | None = None,
    max_iterations: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The S velocities of the layers that explain measured dispersion curves.

    The layers keep their depths. The answer is the model that best fits both
    the curves and the start model, as far as the uncertainties of each ask.

    Parameters
    ----------
    curves : pandas.DataFrame
        A row per measured velocity, as in the table of `dispersion()`:
        ``wave`` (``"rayleigh"`` or ``"love"``),
        ``velocity_type`` (``"phase"`` or ``"group"``), ``period`` (s),
        ``velocity`` (m/s), ``uncertainty`` (m/s, one standard deviation) and
        ``mode`` (0, the fundamental, without the column). Rows that repeat a
        wave, type, mode and period all count.
    velocity_model : pandas.DataFrame or path
        The layers to start from, with densities, as for `dispersion()` but
        without water on top. Make the first layer about a quarter of the
        shortest wavelength thick.
    vs_uncertainty : float or array_like, optional
        How wrong the S velocities of the start model may be: one standard
        deviation in m/s, for all layers or one for each. It is divided by the
        start model's Vs, as the inversion solves for ln Vs. 0 holds a layer
        fixed. The default is 0.4 of its Vs.
    smoothing_length : float, optional
        Over what depth (m) those errors stay alike: they correlate as
        exp(-distance / length), with the distance between the middles of two
        layers, and the half-space at its top. Jumps of the start model stay,
        as only its change is smooth. The default is 1/40 of the longest wave
        (velocity times period) in ``curves``.
    vp_rule : str, default "brocher"
        ``"brocher"`` changes P velocity and density with the S velocity, by
        the ratios of Brocher's (2005) relations, which are extrapolated above
        4500 m/s. ``"fixed"`` keeps those of the start model, as suits soft
        ground below the water table.
    spherical : bool, default False
        Whether the layers are shells of a sphere, as for `dispersion()`.
    max_iterations : int, default 100
        The most steps to take. Most inversions need 10 to 30.

    Returns
    -------
    model : pandas.DataFrame
        The layers with the new ``vp``, ``vs`` and ``density``, ready for every
        program that takes a velocity model, and more columns:
        ``vs_uncertainty`` (m/s, one standard deviation); ``vs_resolution``,
        the part of the start model's variance of the layer that the curves
        remove (0: none, near 1: almost all; with the ``smoothing_length`` a
        layer that the curves do not see shares what they say of its
        neighbours); ``start_vs`` and ``start_vs_uncertainty`` (m/s), those of
        the start model, as used; and ``resolution``, an array for each layer:
        by how many percent its velocity changes for 1 % in each layer of the
        earth. ``np.stack(model.resolution)`` is the resolution matrix. The
        attrs are the ``smoothing_length``, ``vp_rule`` and ``spherical``
        used, the ``iterations``, whether they ``converged``, and
        ``rms_misfit``, the root mean square of the residuals over their
        uncertainties.
    fit : pandas.DataFrame
        ``curves`` with ``predicted``, the velocity of the model, and
        ``residual``, observed minus predicted (m/s); NaN where the model has
        no such mode.

    Raises
    ------
    ValueError
        If a column is missing, a value is not valid, water is on top, or
        `dispersion()` refuses the start model or finds none of the modes in it.

    Warns
    -----
    MissingModeWarning
        If data are left out, as the model has no such mode at their period.
    PoorFitWarning
        If ``rms_misfit`` is above 1.2, or the search stopped before its best
        model.
    ExtrapolationWarning
        If ``vp_rule="brocher"`` changed a layer to more than 5000 m/s.

    Notes
    -----
    ``vs_uncertainty`` of the result is the standard deviation of ln Vs times
    the Vs found. It takes the doubt about the start model as true, and leaves
    out a wrong ``vp_rule``, an interface inside a layer, and other models that
    fit as well: try more than one start model.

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
    model, fit = surface.invert_dispersion(curves, start)
    ```
    """
    data = _inversion.check_curves(curves)
    table = _layer_table(velocity_model, _COLUMNS, program="seis.surface")
    dispersion(table, data["period"][:1], spherical=spherical)  # (checks the model)
    top, _, vs, _ = layers = [table[c].to_numpy() for c in _COLUMNS]
    if not (vs > 0).all():
        raise ValueError("velocity_model: vs must be positive, so no water on top")
    if vs_uncertainty is None:
        vs_uncertainty = 0.4 * vs
    doubt = one_or_each("vs_uncertainty", vs_uncertainty, len(vs), "layers")
    if smoothing_length is None:
        smoothing_length = (data["velocity"] * data["period"]).max() / 40.0
    smoothing_length = positive("smoothing_length", smoothing_length)
    max_iterations = DEFAULTS.value("max_iterations", max_iterations)
    whole = isinstance(max_iterations, int | np.integer) and max_iterations is not True
    if not whole or max_iterations < 1:
        raise ValueError("max_iterations: must be a whole number of at least 1")
    vp_rule = DEFAULTS.value("vp_rule", vp_rule)
    if vp_rule not in ("brocher", "fixed"):
        raise ValueError(f"vp_rule: must be 'brocher' or 'fixed', got {vp_rule!r}")
    spherical = DEFAULTS.value("spherical", spherical)

    factor = _inversion.prior_factor(top, doubt / vs, smoothing_length)
    out = _inversion.invert(layers, data, factor, vp_rule, spherical, max_iterations)
    missing = np.isnan(out.predicted).sum()
    if missing:
        what = f"{missing} of {len(curves)} velocities left out: no such mode there"
        _warn.warn(sw.MissingModeWarning, what)
    misfit = float(np.sqrt(np.nanmean(out.residual**2)))
    if misfit > 1.2:
        what = f"the misfit is {misfit:.2f} times the uncertainties of the data"
        _warn.warn(sw.PoorFitWarning, f"{what}: do not rely on vs_uncertainty")
    if not out.converged:
        _warn.search_stopped("model", "another start model, or more max_iterations")
    if vp_rule == "brocher" and out.vs[doubt > 0].max(initial=0.0) > 5000.0:
        what = "vs above 5000 m/s, where vp_rule='brocher' is far out of its range"
        _warn.warn(sw.ExtrapolationWarning, what)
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
        vp_rule=vp_rule,
        spherical=spherical,
        rms_misfit=misfit,
        iterations=out.iterations,
        converged=bool(out.converged),
    )
    residual = data["velocity"] - out.predicted
    return model, curves.assign(predicted=out.predicted, residual=residual)


def _find(waveforms, periods, velocities, wave, alpha, sources) -> SimpleNamespace:
    """The records of the ``sources``, with the checked ``periods``, ``wave``
    and ``alpha`` to filter them with."""
    periods = numbers("periods", periods)
    wave = DEFAULTS.value("wave", wave)
    if wave not in _measurement.COMPONENTS:
        raise ValueError(f"wave: must be 'rayleigh' or 'love', got {wave!r}")
    alpha = float(DEFAULTS.value("alpha", alpha))
    if not 10.0 <= alpha < np.inf:
        raise ValueError("alpha: must be finite and at least 10")
    table, lanes = _measurement.find_records(waveforms, wave, velocities, **sources)
    if len(table):
        step = 1.0 / float(lanes.rate[table["lane"]].min())
        shortest = _measurement.shortest_period(step, alpha)
        if periods.min() < shortest:
            raise ValueError(
                f"periods: records with a sample every {step:g} s can be measured "
                f"from {shortest:.3g} s, not at {periods.min():g} s"
            )
    return SimpleNamespace(
        table=table, lanes=lanes, periods=periods, wave=wave, alpha=alpha
    )


def _filtered(found, periods, velocities):
    """Each record of ``found`` through the filters; those with samples that
    are not finite are left out, with a warning."""
    broken = []
    for record in found.table.itertuples():
        waves = _measurement.filtered(
            found.lanes, record, periods, velocities, found.alpha
        )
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


@cite("dziewonski1969", "herrmann1973", "levshin1992", "bensen2007", "lin2008")
def measure_dispersion(
    waveforms,
    periods,
    *,
    catalog=None,
    stations=None,
    distance=None,
    origin_time=None,
    wave: str | None = None,
    velocity_model=None,
    start: tuple[float, float] | None = None,
    min_velocity: float | None = None,
    max_velocity: float | None = None,
    alpha: float | None = None,
    min_snr: float | None = None,
    min_wavelengths: float | None = None,
    source_phase: float | None = None,
) -> pd.DataFrame:
    """
    The dispersion curve of the surface wave in each record.

    Measures the group velocity of the fundamental mode at each period, from
    earthquakes or from correlations of noise, and for correlations the phase
    velocity too. The result is what `invert_dispersion()` takes.

    Parameters
    ----------
    waveforms : seis.Patch, seis.Spool or path
        Records, or correlations of the noise at two stations, as
        `Patch.correlate()` gives: those have lags for times. Take the
        instrument's response out first, as it delays the waves.
    periods : array_like of float
        The periods (s) to measure at.
    catalog : Catalog or EventTables, optional
        Earthquakes: each record is measured for every event whose surface
        waves it holds.
    stations : Inventory or DataFrame, optional
        Where the channels are. With ``catalog``, or alone for correlations,
        whose stations are read from ``source_seed_id`` and ``seed_id``.
    distance : float or array_like, optional
        Instead of both: the distance (m) from the source, of all records or
        one for each channel of ``waveforms``.
    origin_time : datetime-like, optional
        With ``distance``, when the source was (`UTCDateTime`, `datetime64` or
        text); not for correlations.
    wave : str, default "rayleigh"
        ``"rayleigh"``, measured on the vertical channels (Z), or ``"love"``,
        on the transverse ones (T), which `seis.waveform.rotate()` makes for
        the azimuth of each event. Other channels are left out; those without a
        code are all measured.
    velocity_model : pandas.DataFrame or path, optional
        For correlations: layers as for `dispersion()`, to measure phase
        velocities with. A record tells them up to a whole number of cycles. The
        number taken is the one whose curve differs from the model's as S
        velocities some 5 % off would make it.
    start : tuple of float, optional
        A period (s) and a velocity (m/s) near the curve to follow. The
        default is the strongest wave at the longest period that has one.
        Give it where a higher mode was followed.
    min_velocity, max_velocity : float, default 2000 and 5000
        The group velocities (m/s) to search. A record must hold them all, and
        10 periods of noise before or after them. With the default ``alpha``,
        a record that reaches ``distance / min_velocity`` plus 14 times the
        longest period after the origin is long enough.
    alpha : float, default 50
        The filters are exp(-alpha (f/f0 - 1)²). A larger one separates periods
        better and waves in time worse.
    min_snr : float, default 5
        The least signal-to-noise ratio: the wave's largest envelope over the
        standard deviation of the noise, after the filter. 0 is no limit.
    min_wavelengths : float, default 3
        The least distance, in wavelengths. 0 is no limit.
    source_phase : float, default pi/4
        For the phase velocities of correlations: how far (rad) the wave is
        ahead of one that left the first station at lag 0. Noise from everywhere
        has pi/4. An earthquake in line with both stations has 0, and with the
        default its phase velocities are too low, by an eighth of a wavelength
        over the distance: 1 to 4 % at 12 to 3 wavelengths.

    Returns
    -------
    pandas.DataFrame
        A row for each velocity: ``record`` (the number of the channel in
        ``waveforms`` and the event, the same in `dispersion_energy()`;
        numbers of records without a curve are missing), ``event_id``,
        ``source_seed_id``, ``seed_id``, ``wave``, ``velocity_type``
        (``"group"`` or ``"phase"``), ``mode`` (0), ``period`` (s),
        ``velocity`` (m/s), ``uncertainty`` (m/s, one standard deviation),
        ``distance`` (m), ``snr``, ``n_wavelengths`` (the distance in
        wavelengths, by the group velocity), ``cycles_from_reference`` (how
        many cycles a phase velocity is from that of ``velocity_model``; NaN
        for group velocities) and ``cycles_settled`` (False for the phase
        velocities of a curve that may be off by whole cycles).

    Raises
    ------
    ValueError
        If a value is not valid, it is not said where the sources are, no
        channel holds the wave, or a period is too short for the sampling rate.

    Warns
    -----
    PeriodSkippedWarning
        For each reason why periods are left out: too near, too weak, no noise
        to compare with, or beyond a jump of the curve.
    CycleSkippingWarning
        If the phase velocities of a curve may be off by whole cycles: another
        number of them fits ``velocity_model`` nearly as well, or none fits it.
        ``cycles_settled`` is False for them.
    MissingWaveformWarning
        If records do not hold the velocities searched, or have samples that
        are not finite.
    EventSkippedWarning
        If events have no time and position, or no record.
    MissingStationWarning
        If stations have no coordinates.

    Notes
    -----
    ``uncertainty`` covers the noise of the record, other waves that arrive
    with the measured one, the width of the filters and, for earthquakes, 10 %
    of a period for the phase of the source. It leaves out errors of the origin
    time and position, which are often larger: at 500 km and 3 km/s, 1 s or
    3 km are 0.6 %. A long source is late by half its duration: add that to
    the origin time. Correlations are as good as the noise comes from
    everywhere: compare those of different months. A wrong number of cycles is
    left out too; ``cycles_settled`` tells where it may be.

    The filters of neighbouring periods overlap: with the default ``alpha``,
    periods less than about 20 % apart measure the same waves, and an inversion
    then thinks itself too sure.

    Examples
    --------
    ```python
    import numpy as np
    from seis import surface

    periods = np.geomspace(5.0, 40.0, 12)
    curves = surface.measure_dispersion(
        records, periods, distance=400e3, origin_time="2024-01-01T00:00:00"
    )
    curves[["period", "velocity", "uncertainty", "snr"]]
    ```
    """
    given = {
        "min_velocity": (positive, min_velocity),
        "max_velocity": (positive, max_velocity),
        "min_snr": (not_negative, min_snr),
        "min_wavelengths": (not_negative, min_wavelengths),
    }
    options = SimpleNamespace(
        **{k: check(k, DEFAULTS.value(k, v)) for k, (check, v) in given.items()}
    )
    if options.min_velocity >= options.max_velocity:
        raise ValueError("min_velocity: must be below max_velocity")
    begin = None if start is None else numbers("start", start)
    if begin is not None and len(begin) != 2:
        raise ValueError("start: must be a period and a velocity")
    options.start = begin
    source_phase = float(DEFAULTS.value("source_phase", source_phase))
    if not np.isfinite(source_phase):
        raise ValueError(f"source_phase: must be finite, got {source_phase}")
    options.source_phase = source_phase
    velocities = options.min_velocity, options.max_velocity
    sources = dict(
        catalog=catalog, stations=stations, distance=distance, origin_time=origin_time
    )
    found = _find(waveforms, periods, velocities, wave, alpha, sources)
    asked = found.periods
    if begin is not None and not asked.min() <= begin[0] <= asked.max():
        raise ValueError("start: its period must be within periods")
    lags = bool(found.lanes.lag.any())
    options.alpha = found.alpha
    options.source_error = 0.0 if lags else _measurement.SOURCE_ERROR
    reference = None
    if velocity_model is not None:
        if len(found.lanes) and not lags:
            raise ValueError(
                "velocity_model: phase velocities are measured from correlations "
                "only, as an earthquake's own phase is not known"
            )
        layers = _layer_table(velocity_model, _COLUMNS, program="seis.surface")
        rows = sensitivity(layers, found.periods, wave=found.wave)
        if rows["velocity"].isna().any():
            raise ValueError(f"velocity_model: has no {found.wave} wave")
        rows = rows[rows["velocity_type"] == "phase"]
        reference = _measurement.reference(layers, rows)

    filters = _measurement.centres(found.periods, found.alpha)
    curves, left = [], {reason: [] for reason in _measurement.REASONS}
    unsettled, needed = [], 0.0
    for record, waves in _filtered(found, filters, velocities):
        curve = _measurement.measure(
            waves, filters, found.periods, record.distance, options, reference
        )
        name = record.seed_id or f"record {record.Index}"
        for why in curve.why[curve.why != ""]:
            left[why].append(name)
        if (curve.why == "short").any():
            until = _measurement.needed(record.distance, filters, velocities)
            needed = max(needed, until)
        curve.record = record.Index
        curves.append(curve)
        if not curve.settled:
            unsettled.append(f"{record.source_seed_id} {name}".strip())
    until = f"{np.ceil(needed):g} s {'of lag' if lags else 'after the origin'}"
    for reason, items in left.items():
        _warn.warn_events(
            sw.PeriodSkippedWarning,
            f"left out ({_measurement.REASONS[reason].format(needed=until)})",
            items,
            noun="period(s)",
            count=len(items),
        )
    _warn.warn_events(
        sw.CycleSkippingWarning,
        "whose phase velocities may be off by whole cycles, as velocity_model does not "
        "settle their number (cycles_settled is False; longer periods, a nearer pair "
        "of stations or a better model would settle it)",
        unsettled,
        noun="curve(s)",
        count=len(unsettled),
    )
    return _measurement.result(found.table, found.wave, found.periods, curves)


@cite("dziewonski1969", "herrmann1973")
def dispersion_energy(
    waveforms,
    periods,
    velocities,
    *,
    catalog=None,
    stations=None,
    distance=None,
    origin_time=None,
    wave: str | None = None,
    alpha: float | None = None,
) -> Patch:
    """
    How large each record is at each period and group velocity.

    `measure_dispersion()` follows a ridge of it: draw both to see whether that
    is the right one.

    Parameters
    ----------
    waveforms : seis.Patch, seis.Spool or path
        The records or correlations, as for `measure_dispersion()`.
    periods : array_like of float
        The periods (s) of the filters.
    velocities : array_like of float
        The group velocities (m/s), increasing.
    catalog, stations, distance, origin_time
        Where the sources are, as for `measure_dispersion()`.
    wave : str, default "rayleigh"
        ``"rayleigh"`` or ``"love"``.
    alpha : float, default 50
        The width of the filters, as for `measure_dispersion()`.

    Returns
    -------
    seis.Patch
        The envelopes of the filtered records on ``(record, period,
        velocity)``, in the unit of the records, with ``event_id``,
        ``source_seed_id``, ``seed_id`` and ``distance`` (m) for each record.
        The labels of ``record`` are the numbers that `measure_dispersion()`
        gives for the same ``waveforms`` and ``catalog``.

    Raises
    ------
    ValueError
        As `measure_dispersion()`.

    Warns
    -----
    MissingWaveformWarning
        If records do not hold the velocities, or have samples that are not
        finite.
    EventSkippedWarning, MissingStationWarning
        As `measure_dispersion()`.

    Examples
    --------
    ```python
    import numpy as np
    from seis import surface

    energy = surface.dispersion_energy(
        records,
        np.geomspace(5.0, 40.0, 60),
        np.arange(2000.0, 5000.0, 20.0),
        distance=400e3,
        origin_time="2024-01-01T00:00:00",
    )
    ridge = energy.data[0] / energy.data[0].max(axis=1, keepdims=True)
    ```
    """
    velocities = numbers("velocities", velocities)
    if len(velocities) < 2 or (np.diff(velocities) <= 0).any():
        raise ValueError("velocities: must be two or more, increasing")
    sources = dict(
        catalog=catalog, stations=stations, distance=distance, origin_time=origin_time
    )
    ends = velocities[0], velocities[-1]
    found = _find(waveforms, periods, ends, wave, alpha, sources)
    order = np.argsort(found.periods, kind="stable")
    periods = found.periods[order]
    kept, data = [], []
    for record, waves in _filtered(found, periods, ends):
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
        {"category": "dispersion", "velocity_type": "group", "wave": found.wave},
    )


@cite("park1998")
def pick_dispersion(
    image,
    *,
    mode: int = 0,
    guide=None,
    wave: str | None = None,
    velocity_type: str | None = None,
    velocity_model=None,
    min_height: float | None = None,
    min_wavelength: float | None = None,
    max_wavelength: float | None = None,
) -> pd.DataFrame:
    """
    The dispersion curve along the strongest ridge of an image.

    Follows the peaks of the image from period to period. The result is what
    `invert_dispersion()` takes. Draw the curve on the image before you use it.

    Parameters
    ----------
    image : seis.Patch, seis.Spool or path
        Velocity against frequency or period, as `Patch.dispersion_phase_shift()`
        and `dispersion_energy()` make it. Other dimensions, such as shots, and
        the patches of a spool are repeats: their mean is picked. To look for the
        curve in a part of the image, select it:
        ``image.select(velocity=(300.0, 600.0))``.
    mode : int, default 0
        The mode that the curve is, by your judgement: it goes into the table and
        changes no pick. The strongest ridge is most often the fundamental mode,
        0. For a higher one, say with ``guide`` or a part of the image which
        ridge it is.
    guide : array_like, optional
        Points ``(period, velocity)``, in s and m/s, that the curve passes: it is
        then made of the ridges within about half the width of a peak of them,
        and not of the strongest.
    wave : str, optional
        ``"rayleigh"`` or ``"love"``. The default is what the image states, else
        ``"rayleigh"``.
    velocity_type : str, optional
        ``"phase"`` or ``"group"``. The default is what the image states, else
        ``"phase"``.
    velocity_model : pandas.DataFrame or path, optional
        Layers as for `dispersion()`, to check ``mode`` with: a warning tells if
        the curve is nearer to another mode of the model. It changes no pick.
    min_height : float, optional
        Leave out peaks lower than this, before they are followed. The default
        keeps all. 0.5 is a good start for `Patch.dispersion_phase_shift()`; see
        Notes.
    min_wavelength, max_wavelength : float, optional
        The wavelengths (m) to pick. The defaults are twice the spacing of the
        line and a third of its length, where the image states them.

    Returns
    -------
    pandas.DataFrame
        A row for each period with a velocity: ``wave``, ``velocity_type``,
        ``mode``, ``period`` (s), ``velocity`` (m/s), ``uncertainty`` (m/s, one
        standard deviation), ``height`` and ``n_wavelengths``, the length of the
        line in wavelengths (NaN where the image doesn't state it). The height
        is that of the peak: how well the channels agree, 1 at best, or for an
        image with a unit the part of the largest value of the period.

    Raises
    ------
    ValueError
        If the image lacks velocities or periods, its patches differ in them, or
        a value is not valid.

    Warns
    -----
    PeriodSkippedWarning
        For each reason why periods have no velocity: waves too short or too long
        for the line, peaks that are too low, or no curve there.
    CurveWarning
        If another ridge at the same periods is at least half as strong, no ridge
        passes a point of ``guide``, the curve is nearer to another mode of
        ``velocity_model``, or the velocities of the image are too far apart for
        the width of its peaks.

    Notes
    -----
    From three repeats on, ``uncertainty`` comes from leaving out each in turn
    (in up to 20 groups of neighbours), and 3 % of the width of a peak is added
    for what all have in common. That width, as a part of the velocity, is the
    wavelength over the length of the line. With fewer repeats it comes from the
    height and the number of channels, and without a line half the width of the
    peak is given, which is too much. It leaves out a curve that is another mode,
    and two modes that make one peak.

    How often picks are wrong, and what the limits do to that, is in the user
    guide.

    Examples
    --------
    ```python
    import numpy as np
    from seis import surface

    image = shots.dispersion_phase_shift(
        np.arange(100.0, 700.0, 2.0), approx_freq=(5.0, 50.0)
    )
    curve = surface.pick_dispersion(image, min_height=0.5)
    ```
    """
    if not isinstance(mode, int | np.integer) or mode is True or mode < 0:
        raise ValueError(f"mode: must be a whole number of at least 0, got {mode!r}")
    if guide is not None:
        guide = np.asarray(guide, dtype=np.float64)
        if guide.ndim != 2 or guide.shape[1] != 2 or not len(guide):
            raise ValueError("guide: must be a list of points (period, velocity)")
        if not ((guide > 0) & (guide < np.inf)).all():
            raise ValueError("guide: periods and velocities must be positive")
    images = _picking.read(image)
    names = {"wave": ("rayleigh", "love"), "velocity_type": ("phase", "group")}
    given = {"wave": wave, "velocity_type": velocity_type}
    for name, allowed in names.items():
        value = given[name] or images.attrs.get(name) or allowed[0]
        if value not in allowed:
            raise ValueError(f"{name}: must be {allowed[0]!r} or {allowed[1]!r}")
        names[name] = value
    shortest = _picking.SHORTEST * images.spacing
    longest = _picking.LONGEST * images.length
    if min_wavelength is not None:
        shortest = not_negative("min_wavelength", min_wavelength)
    if max_wavelength is not None:
        longest = positive("max_wavelength", max_wavelength)
    if min_height is not None:
        min_height = not_negative("min_height", min_height)
    options = SimpleNamespace(
        guide=guide, min_height=min_height or 0.0, shortest=shortest, longest=longest
    )
    found = _picking.pick(images, options)
    table = found.table
    for at, (name, value) in enumerate(names.items()):
        table.insert(at, name, pd.Series(value, index=table.index, dtype="str"))
    table.insert(2, "mode", int(mode))

    for reason, text in _picking.REASONS.items():
        _warn.warn_events(
            sw.PeriodSkippedWarning,
            f"left out ({text.format(**vars(options))})",
            [f"{1.0 / f:.3g} s" for f in images.frequency[found.why == reason][::-1]],
            noun="period(s)",
        )
    _warn.warn_events(
        sw.CurveWarning,
        "of guide that no ridge passes",
        [f"({period:.3g} s, {velocity:.4g} m/s)" for period, velocity in found.lost],
        noun="point(s)",
    )
    _warn.warn_events(
        sw.CurveWarning,
        "at which the image has too few velocities for the width of its peaks",
        [f"{period:.3g} s" for period in table["period"][found.coarse]],
        noun="period(s)",
    )
    if found.rival:
        period, velocity = found.rival
        _warn.warn(
            sw.CurveWarning,
            f"another curve, at {velocity:.4g} m/s and {period:.3g} s, is at least "
            "half as strong: draw the image, and say with guide which of them to take",
        )
    if velocity_model is not None and len(table):
        nearest = _nearest_mode(table, velocity_model)
        if nearest != mode:
            what = f"the curve is nearer to mode {nearest} of velocity_model than to"
            _warn.warn(sw.CurveWarning, f"{what} mode {mode}, which it is named")
    return table


def _nearest_mode(curve, velocity_model) -> int:
    """The mode of the model that is nearest to a table of one curve."""
    of, mode = curve.iloc[0], int(curve["mode"].iloc[0])
    model = dispersion(
        velocity_model, curve["period"], wave=of["wave"], n_modes=mode + 3
    )
    model = model[model["velocity_type"] == of["velocity_type"]]
    velocity = model["velocity"].to_numpy().reshape(mode + 3, -1)
    # (a mode that lacks most of the periods is as far as can be)
    off = np.abs(np.log(velocity / curve["velocity"].to_numpy()))
    return int(np.argmin(np.median(np.nan_to_num(off, nan=np.inf), axis=1)))
