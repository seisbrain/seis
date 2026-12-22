"""Dispersion of surface waves: the public functions of `seis.surface`."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import xarray as xr

from seis._seis import surface as _surface
from seis.citations import cite
from seis.core._params import Defaults
from seis.core.velocity import _layer_table

DEFAULTS = Defaults(_surface.DEFAULTS)
"""
Defaults of the keywords left ``None`` (read-only): ``wave``, ``n_modes``
and ``spherical``.
"""

LIMITS = MappingProxyType(dict(_surface.LIMITS))
"""
Largest inputs of a call (read-only; more are a ValueError): ``max_layers``,
``max_values`` (of one output array), and the thickness of the model at each
period: ``max_half_waves`` (half vertical wavelengths of its S waves, about
the number of its modes) and ``max_radians`` (radians of its slowest wave).
"""

_COLUMNS = ("depth", "vp", "vs", "density")

_ATTRS = {
    "phase_velocity": {"units": "m/s", "long_name": "phase velocity"},
    "group_velocity": {"units": "m/s", "long_name": "group velocity"},
    **{
        f"d{of}_d{to}": {"units": units, "long_name": f"d({of} velocity)/d({to})"}
        for of in ("phase", "group")
        for to, units in {
            "vp": "1",
            "vs": "1",
            "density": "m/s/(kg/m^3)",
            "thickness": "1/s",
        }.items()
    },
}


def _compute(function, velocity_model, periods, keywords) -> xr.Dataset:
    """What the binding's ``function`` returns, with its axes."""
    _surface.check_params(**keywords)
    table = _layer_table(velocity_model, _COLUMNS, program="seis.surface")
    columns = [table[c].to_numpy() for c in _COLUMNS]
    periods = np.atleast_1d(np.asarray(periods, dtype=np.float64))
    values = function(*columns, periods, **keywords)
    for v in values.values():
        v.flags.writeable = False
    dims = ("mode", "period", "depth")
    coords = {
        "mode": np.arange(len(values["phase_velocity"])),
        "period": ("period", periods, {"units": "s"}),
    }
    if any(v.ndim == 3 for v in values.values()):
        coords["depth"] = ("depth", columns[0], {"units": "m"})
    return xr.Dataset(
        {k: (dims[: v.ndim], v, _ATTRS[k]) for k, v in values.items()},
        coords=coords,
        attrs={k: DEFAULTS.value(k, keywords.get(k)) for k in ("wave", "spherical")},
    )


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
) -> xr.Dataset:
    """
    The phase and group velocities of the surface waves of a layered model.

    Parameters
    ----------
    velocity_model : xarray.Dataset, pandas.DataFrame or path
        Layers over a half-space, with densities: a 1D model
        (`seis.core.velocity.layered_model()` with ``density=``), a table
        with a row per layer (``depth`` or ``top`` of the layer in m, ``vp``
        and ``vs`` in m/s, ``density`` in kg/m³), or a file of either
        (`seis.io.read_velocity_model()`). The first top is the surface.
        Water is a first layer with a ``vs`` of 0, in a DataFrame.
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
    xarray.Dataset
        ``phase_velocity`` and ``group_velocity`` (m/s) on dims
        ``(mode, period)``, float64 and read-only; NaN where the model has
        no such mode, as higher modes have none at long periods. The attrs
        are ``wave`` and ``spherical``.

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
    waves.group_velocity.sel(mode=0, period=20.0)
    ```
    """
    keywords = DEFAULTS.collect(locals())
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
) -> xr.Dataset:
    """
    How the velocities of the surface waves depend on each layer.

    Parameters
    ----------
    velocity_model : xarray.Dataset, pandas.DataFrame or path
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
    xarray.Dataset
        The velocities of `dispersion()`, and on dims
        ``(mode, period, depth)`` their partial derivatives to the
        properties of the layer whose top is at ``depth``: ``dphase_dvp``,
        ``dphase_dvs``, ``dphase_ddensity`` (m/s per kg/m³) and
        ``dphase_dthickness`` (m/s per m, the layers below moving with it; 0
        for the half-space), and ``dgroup_dvp``, ``dgroup_dvs``,
        ``dgroup_ddensity`` and ``dgroup_dthickness``. They are float64 and
        read-only, and NaN where the model has no such mode.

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
    s = surface.sensitivity(model, [10.0, 20.0, 40.0])
    (s.dphase_dvs * 0.01 * model.vs).sum("depth")
    ```
    """
    keywords = DEFAULTS.collect(locals())
    return _compute(_surface.sensitivity, velocity_model, periods, keywords)
