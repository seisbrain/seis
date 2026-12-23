"""Dispersion of surface waves: the public functions of `seis.surface`."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pandas as pd

import seis.warnings as sw
from seis._seis import surface as _surface
from seis.citations import cite
from seis.core import _warn
from seis.core._params import Defaults
from seis.core.velocity import _layer_table, layered_model
from seis.surface import _inversion

DEFAULTS = Defaults(
    {
        **_surface.DEFAULTS,
        "vs_uncertainty": None,
        "smoothing_length": None,
        "vp_rule": "brocher",
        "max_iterations": 100,
    }
)
"""
Defaults of the keywords left ``None`` (read-only): ``wave``, ``n_modes``
and ``spherical`` of all functions, the others of `invert_dispersion()`. It
works out those that are None here (``vs_uncertainty`` and
``smoothing_length``) from the start model and the curves.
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
    waves, types = (pd.Series(x, dtype="str").array for x in ([wave], of))
    labels = {
        "wave": waves[np.zeros_like(which)],
        "velocity_type": types[which],
        "mode": mode,
        "period": periods[period],
    }
    if to:
        labels["depth"] = depth[layer[0]]
    out = pd.DataFrame(labels)
    out["velocity"] = np.repeat(velocity, len(depth) if to else 1)
    for name in to:
        parts = [values[f"d{k}_d{name}"].ravel() for k in of]
        out[f"dvelocity_d{name}"] = np.concatenate(parts)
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
        The new layers, as of `seis.core.velocity.layered_model()`.
    errors : pandas.DataFrame
        A row for each layer: ``depth`` (m), ``vs_uncertainty`` (m/s, one
        standard deviation), ``start_vs_uncertainty`` (that of the start
        model, as used), ``vs_resolution``, the part of the start model's
        variance of the layer that the curves remove (0: none, near 1: almost
        all; with the ``smoothing_length`` a layer that the curves do not see
        shares what they say of its neighbours), and ``resolution``, an array
        for each layer: by how many percent its velocity changes for 1 % in
        each layer of the earth. ``np.stack(errors.resolution)`` is the
        resolution matrix. The attrs are the ``smoothing_length``, ``vp_rule``
        and ``spherical`` used, the ``iterations``, whether they
        ``converged``, and ``rms_misfit``, the root mean square of the
        residuals over their uncertainties.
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
    seis.warnings.MissingModeWarning
        If data are left out, as the model has no such mode at their period.
    seis.warnings.PoorFitWarning
        If ``rms_misfit`` is above 1.2, or the iterations stop too early.
    seis.warnings.ExtrapolationWarning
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
    model, errors, fit = surface.invert_dispersion(curves, start)
    ```
    """
    data = _inversion.check_curves(curves)
    table = _layer_table(velocity_model, _COLUMNS, program="seis.surface")
    dispersion(table, data["period"][:1], spherical=spherical)  # (checks the model)
    top, _, vs, _ = layers = [table[c].to_numpy() for c in _COLUMNS]
    if not (vs > 0).all():
        raise ValueError("velocity_model: vs must be positive, so no water on top")
    doubt = 0.4 * vs if vs_uncertainty is None else np.asarray(vs_uncertainty, float)
    if doubt.shape not in ((), vs.shape) or not ((doubt >= 0) & (doubt < np.inf)).all():
        raise ValueError("vs_uncertainty: must be one or one per layer, 0 or more")
    doubt = np.array(np.broadcast_to(doubt, vs.shape))
    if smoothing_length is None:
        smoothing_length = (data["velocity"] * data["period"]).max() / 40.0
    if not 0 < smoothing_length < np.inf:
        raise ValueError("smoothing_length: must be finite and positive")
    max_iterations = DEFAULTS.value("max_iterations", max_iterations)
    whole = isinstance(max_iterations, int | np.integer) and max_iterations is not True
    if not whole or max_iterations < 1:
        raise ValueError("max_iterations: must be a whole number of at least 1")
    vp_rule = DEFAULTS.value("vp_rule", vp_rule)
    if vp_rule not in ("brocher", "fixed"):
        raise ValueError(f"vp_rule: must be 'brocher' or 'fixed', not {vp_rule!r}")
    spherical = DEFAULTS.value("spherical", spherical)

    factor = _inversion.prior_factor(top, doubt / vs, smoothing_length)
    out = _inversion.invert(layers, data, factor, vp_rule, spherical, max_iterations)
    missing = np.isnan(out.predicted).sum()
    if missing:
        what = f"{missing} of {len(curves)} velocities left out: no such mode there"
        _warn.warn(sw.MissingModeWarning, what)
    misfit = float(np.sqrt(np.nanmean(out.residual**2)))
    if misfit > 1.2 or not out.converged:
        end = "" if out.converged else " and it stopped before its best model"
        what = f"the misfit is {misfit:.2f} times the uncertainties of the data{end}"
        _warn.warn(sw.PoorFitWarning, f"{what}: do not rely on vs_uncertainty")
    if vp_rule == "brocher" and out.vs[doubt > 0].max(initial=0.0) > 5000.0:
        what = "vs above 5000 m/s, where vp_rule='brocher' is far out of its range"
        _warn.warn(sw.ExtrapolationWarning, what)
    # (of ln Vs, as the inversion has them; a layer held fixed has 0 of both)
    before = np.where(doubt > 0, doubt / vs, 1.0)
    left = np.where(doubt > 0, (out.uncertainty / out.vs / before) ** 2, 1.0)
    out.resolution.flags.writeable = False
    errors = pd.DataFrame(
        {
            "depth": top,
            "vs_uncertainty": out.uncertainty,
            "start_vs_uncertainty": doubt,
            "vs_resolution": 1.0 - left,
            "resolution": list(out.resolution),
        }
    )
    errors.attrs = dict(vp_rule=vp_rule, spherical=spherical, rms_misfit=misfit)
    errors.attrs["smoothing_length"] = float(smoothing_length)
    errors.attrs |= dict(iterations=out.iterations, converged=bool(out.converged))
    residual = data["velocity"] - out.predicted
    fit = curves.assign(predicted=out.predicted, residual=residual)
    model = layered_model(top, out.vp, out.vs, density=out.density)
    return model, errors, fit
