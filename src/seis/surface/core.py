"""Dispersion of surface waves: the public functions of `seis.surface`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from seis._seis import surface as _surface
from seis.citations import cite
from seis.core._params import Defaults

DEFAULTS = Defaults(_surface.DEFAULTS)
"""
Defaults of the keywords left ``None`` (read-only): ``wave``, ``n_modes``
and ``spherical``.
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


def _model(velocity_model, density) -> list[np.ndarray]:
    """The model's `_COLUMNS`; the binding checks their values."""
    from seis.io import as_velocity_model

    model = as_velocity_model(
        velocity_model, program="seis.surface", only_1d="give a layered model"
    )
    if isinstance(model, xr.Dataset):
        if set(model.dims) != {"depth"}:
            raise ValueError(
                "seis.surface supports 1D velocity models only (a Dataset on "
                "depth); give a layered model"
            )
        model = model.to_dataframe().reset_index()
    if not isinstance(model, pd.DataFrame):
        raise TypeError(
            "velocity_model must be an xarray.Dataset, a DataFrame or a path, not "
            f"{type(model).__name__}"
        )
    if "depth" not in model.columns:
        model = model.rename(columns={"top": "depth"})
    if density is not None:
        if "density" in model.columns:
            raise ValueError("density: the velocity_model has densities of its own")
        density = np.asarray(density, dtype=np.float64)
        if density.shape not in ((), (len(model),)):
            raise ValueError(
                f"density: must be one value or one per layer ({len(model)}), got "
                f"shape {density.shape}"
            )
        model = model.assign(density=density)
    missing = [c for c in _COLUMNS if c not in model.columns]
    if missing:
        raise ValueError(
            f"velocity_model: has no {', '.join(missing)}; it needs "
            f"{', '.join(_COLUMNS)} (a layered_model() has no density: give density=)"
        )
    return [model[c].to_numpy(dtype=np.float64) for c in _COLUMNS]


def _compute(function, velocity_model, density, periods, keywords) -> xr.Dataset:
    """What the binding's ``function`` returns, with its axes."""
    _surface.check_params(**keywords)
    columns = _model(velocity_model, density)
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
    density=None,
    wave: str | None = None,
    n_modes: int | None = None,
    spherical: bool | None = None,
) -> xr.Dataset:
    """
    The phase and group velocities of the surface waves of a layered model.

    Parameters
    ----------
    velocity_model : xarray.Dataset, pandas.DataFrame or path
        Layers over a half-space: a 1D model
        (`seis.core.velocity.layered_model()`), a table with a row per layer
        (``depth`` or ``top`` of the layer in m, ``vp`` and ``vs`` in m/s,
        ``density`` in kg/m³), or a file that
        `seis.io.read_velocity_model()` reads. The first top is the surface.
        Water is a first layer with a ``vs`` of 0, in a table.
    periods : array_like of float
        Periods (s), in any order.
    density : float or array_like of float, optional
        Density (kg/m³) of each layer, or one for all, for a model that has
        none.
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
        first layer, or a period is so short that the model is thousands of
        wavelengths thick.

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
        [0.0, 10000.0, 35000.0], [5800.0, 6600.0, 8000.0], [3400.0, 3800.0, 4500.0]
    )
    waves = surface.dispersion(
        model, np.arange(5.0, 60.0), density=[2700.0, 2900.0, 3300.0], n_modes=2
    )
    waves.group_velocity.sel(mode=0, period=20.0)
    ```
    """
    keywords = DEFAULTS.collect(locals())
    return _compute(_surface.dispersion, velocity_model, density, periods, keywords)


@cite(
    "herrmann2013cps", "haskell1953", "dunkin1965", "wittrick1971",
    "schwab1972", "biswas1972", "novotny1970", "rodi1975", "cercato2007",
)  # fmt: skip
def sensitivity(
    velocity_model,
    periods,
    *,
    density=None,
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
    density : float or array_like of float, optional
        Density (kg/m³) of each layer, or one for all, for a model that has
        none.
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

    Examples
    --------
    The change of the phase velocities for S velocities 1 % higher:

    ```python
    import numpy as np
    from seis import surface
    from seis.core import velocity

    model = velocity.layered_model(
        [0.0, 10000.0, 35000.0], [5800.0, 6600.0, 8000.0], [3400.0, 3800.0, 4500.0]
    )
    s = surface.sensitivity(model, [10.0, 20.0, 40.0], density=[2700.0, 2900.0, 3300.0])
    (s.dphase_dvs * 0.01 * model.vs).sum("depth")
    ```
    """
    keywords = DEFAULTS.collect(locals())
    return _compute(_surface.sensitivity, velocity_model, density, periods, keywords)
