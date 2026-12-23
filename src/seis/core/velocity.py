"""
Velocity models: one-dimensional layered models, which are tables
(`pandas.DataFrame`, `layered_model()`), and three-dimensional model grids
(`seis.Spool`, `velocity_grid()`). `check_velocity_model()` checks either.

A 1D model has a row for each layer, from the top down, and the columns
``depth``, the top of the layer (m below sea level, strictly increasing;
the last layer is the half-space), ``vp`` and ``vs`` (m/s). It may also
have ``density`` (kg/m³) and the quality factors ``qp`` and ``qs``, which
some programs need and the others leave alone; other columns are ignored.
``attrs["name"]`` is a short name used in program input files (default
``"seis"``):

```python
from seis.core import velocity

model = velocity.layered_model([0.0, 4000.0], [5000.0, 6000.0], [2900.0, 3500.0])
len(model), model.vp[1]  # (2, 6000.0)
```

Any table with these columns is a 1D model: ``model.loc[1, "vp"] = 6100.0``
changes a layer, ``model[model.depth <= 15000.0]`` cuts the model, and
``model.vp / model.vs`` are its Vp/Vs ratios. The velocities of a layer are
constant. A table with a column ``discontinuity`` is no layered model but a
TauP profile, whose velocities are linear between its points
(`seis.taup.io`): `layered_model_from_profile()` cuts one into layers.

A 3D model is a spool of ``vp`` and optionally ``vs``: a grid each (m/s,
``VELOCITY_METERS`` grids on ``("x", "y", "depth")`` in metres, see
`seis.core.grid`), which the attr ``quantity`` names:

```python
model = velocity.velocity_grid(vp, vs, x=x, y=y, depth=depth, projection=frame)
vp = model.select(quantity="vp")[0]
shallow = model.select(depth=(None, 5000.0))  # cuts vp and vs
```

Its values are cell values, as NonLinLoc's Vel2Grid writes them: the value
at node ``(i, j, k)`` is the velocity of the cell that extends from that
node in +x, +y and +depth. For example, ``vp.data[0, 0, 0]`` of a grid with
origin depth 0 and spacing 1000 m is the velocity between 0 and 1000 m
depth.

Both read the same way along depth: a value applies from its depth
downward, a layer from its top and a 3D cell from its node.
"""

from __future__ import annotations

import contextlib
import math
from typing import TypeGuard

import numpy as np
import pandas as pd

import seis.warnings as sw
from seis._patch import Patch, Spool
from seis.citations import cite
from seis.core import _warn
from seis.core._arrays import unmasked
from seis.core._checks import require_columns
from seis.core.grid import evenly_spaced, geometry, make_grid, projection_of
from seis.core.proj import as_projection

__all__ = [
    "check_layered_model",
    "check_velocity_grid",
    "check_velocity_model",
    "density_from_vp",
    "is_layered",
    "layer_nodes",
    "layered_model",
    "layered_model_from_profile",
    "layered_to_grid",
    "require_1d",
    "velocity_at",
    "velocity_grid",
    "vp_from_vs",
]

#: The columns of a 1D model: those it has, and those it may have.
_LAYER_COLUMNS = ("depth", "vp", "vs")
_OPTIONAL_LAYER_COLUMNS = ("density", "qp", "qs")
#: The column that tells a TauP profile from a 1D model.
_PROFILE_COLUMN = "discontinuity"
#: No model is slower everywhere (m/s): one that is, is in km/s.
_SLOWEST_VP = 50.0
#: Nor is one lighter everywhere (kg/m³): one that is, is in g/cm³.
_LEAST_DENSITY = 50.0
# Brocher (2005), eq. 9 and eq. 1, in km/s and g/cm³
_VP_FROM_VS = np.polynomial.Polynomial([0.9409, 2.0947, -0.8206, 0.2683, -0.0251])
_DENSITY_FROM_VP = np.polynomial.Polynomial(
    [0.0, 1.6612, -0.4721, 0.0671, -0.0043, 0.000106]
)


def layered_model(
    depth, vp, vs, *, density=None, qp=None, qs=None, name: str = "seis"
) -> pd.DataFrame:
    """
    A 1D model of constant-velocity layers over a half-space.

    The model is checked by `check_layered_model()`, which refuses velocities
    in km/s and densities in g/cm³. Depths in km are not told from thin layers:
    a model whose last layer starts at 30 is 30 m thick.

    Parameters
    ----------
    depth : array_like
        Depth of the top of each layer in m, positive down and strictly
        increasing. The last layer is the half-space.
    vp : array_like
        P velocity of each layer in m/s.
    vs : array_like
        S velocity of each layer in m/s.
    density : array_like, optional
        Density of each layer in kg/m³.
    qp : array_like, optional
        Quality factor of P waves in each layer (``inf`` for no
        attenuation).
    qs : array_like, optional
        Quality factor of S waves in each layer, as ``qp``.
    name : str, default "seis"
        A short model name used in program input files.

    Returns
    -------
    pandas.DataFrame
        A row for each layer: ``depth``, ``vp``, ``vs`` and what else is
        given of ``density``, ``qp`` and ``qs``, all float64.

    Raises
    ------
    ValueError
        If the arrays are not one-dimensional real numbers, are empty or differ
        in length, or the model fails `check_layered_model()`.

    Examples
    --------
    ```python
    from seis.core import velocity

    model = velocity.layered_model(
        [0.0, 4000.0, 15000.0],
        [5000.0, 6000.0, 6600.0],
        [2900.0, 3500.0, 3800.0],
        name="crust",
    )
    model.loc[1, "vp"], model.attrs["name"]  # (6000.0, 'crust')
    ```
    """
    given = dict(depth=depth, vp=vp, vs=vs)
    more = dict(density=density, qp=qp, qs=qs)
    given |= {n: v for n, v in more.items() if v is not None}
    arrays = {}
    for n, v in given.items():
        v = unmasked(v) if np.ma.isMaskedArray(v) else np.asarray(v)
        arrays[n] = _floats(np.atleast_1d(v), n)
    if any(a.ndim != 1 for a in arrays.values()):
        raise ValueError(f"{', '.join(arrays)} must be one-dimensional")
    if len({len(a) for a in arrays.values()}) > 1 or len(arrays["depth"]) == 0:
        raise ValueError(f"{', '.join(arrays)} must be non-empty and equally long")
    model = pd.DataFrame(arrays)
    model.attrs["name"] = str(name)
    return check_layered_model(model)


def layered_model_from_profile(
    depth, vp, vs, *, gradient_step: float, name: str = "seis"
) -> pd.DataFrame:
    """
    A `layered_model()` of a piecewise-linear velocity profile.

    The profile's velocities are linear between points at different depths,
    two points that share a depth make an interface, and the last point's
    velocities continue below it as the half-space. A velocity gradient
    becomes layers of at most ``gradient_step`` m, each at the velocity at
    its middle (the mean over the layer); two points at different depths
    with the same velocities make one layer, and neighbouring layers with
    the same velocities are merged. This is how a GrowClust velocity model
    file and a NonLinLoc ``LAYER`` model with gradients
    (`seis.io.read_velocity_model()`) become constant layers.

    Parameters
    ----------
    depth : array_like of float
        Depths of the profile's points (m), not decreasing.
    vp : array_like of float
        P velocities at the points (m/s).
    vs : array_like of float
        S velocities at the points (m/s).
    gradient_step : float
        Largest thickness (m) of the layers a gradient is cut into;
        positive.
    name : str, default "seis"
        The model's name (``attrs["name"]``).

    Returns
    -------
    pandas.DataFrame
        The 1D model of constant layers.

    Raises
    ------
    ValueError
        If ``gradient_step`` is not positive, the arrays are empty or of
        different lengths, or the depths decrease.
    """
    depth, vp, vs = (
        _floats(np.atleast_1d(np.asarray(v)), n)
        for v, n in zip((depth, vp, vs), ("depth", "vp", "vs"), strict=True)
    )
    if not gradient_step > 0:
        raise ValueError(f"gradient_step: must be positive, got {gradient_step}")
    if not (len(depth) == len(vp) == len(vs)) or len(depth) == 0:
        raise ValueError("depth, vp and vs must be non-empty and equally long")
    if np.any(np.diff(depth) < 0):
        raise ValueError("profile depths must not decrease")
    tops, layer_vp, layer_vs = [], [], []
    for k in range(len(depth) - 1):
        z1, z2 = depth[k], depth[k + 1]
        if z2 == z1:
            continue  # an interface
        n = max(1, int(np.ceil((z2 - z1) / gradient_step - 1e-9)))
        if vp[k] == vp[k + 1] and vs[k] == vs[k + 1]:
            n = 1
        # Mean velocity of each sublayer: the linear profile at its middle.
        frac = (np.arange(n) + 0.5) / n
        tops.extend(z1 + (z2 - z1) * np.arange(n) / n)
        layer_vp.extend(vp[k] + (vp[k + 1] - vp[k]) * frac)
        layer_vs.extend(vs[k] + (vs[k + 1] - vs[k]) * frac)
    tops.append(depth[-1])  # the half-space
    layer_vp.append(vp[-1])
    layer_vs.append(vs[-1])
    # Neighbouring layers with the same velocities are one layer.
    keep = [0] + [
        k
        for k in range(1, len(tops))
        if (layer_vp[k], layer_vs[k]) != (layer_vp[k - 1], layer_vs[k - 1])
    ]
    return layered_model(
        np.asarray(tops)[keep],
        np.asarray(layer_vp)[keep],
        np.asarray(layer_vs)[keep],
        name=name,
    )


def _relation(polynomial, values, name: str, low: float, high: float):
    """A relation of Brocher (2005), with a warning outside its range (m/s)."""
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"{name}: must be finite and positive")
    if np.any((values < low) | (values > high)):
        what = f"{name} outside {low:g} to {high:g} m/s, the range of Brocher (2005)"
        _warn.warn(sw.RiskySettingWarning, what)
    return 1000.0 * polynomial(values / 1000.0)


@cite("brocher2005")
def vp_from_vs(vs):
    """
    The P velocity that rocks with an S velocity have on average.

    By Brocher (2005, eq. 9), for a first model where nothing better is known.
    Soft ground below the water table has a higher one.

    Parameters
    ----------
    vs : float or array_like
        S velocity in m/s, up to 4500. Above 5800 the P velocity falls.

    Returns
    -------
    numpy.ndarray or numpy.float64
        P velocity in m/s.

    Raises
    ------
    ValueError
        If a velocity is not finite and positive.

    Warns
    -----
    RiskySettingWarning
        If a velocity is above 4500 m/s.

    Examples
    --------
    ```python
    from seis.core import velocity

    vp = velocity.vp_from_vs([2500.0, 3500.0])
    density = velocity.density_from_vp(vp)
    ```
    """
    return _relation(_VP_FROM_VS, vs, "vs", 0.0, 4500.0)


@cite("brocher2005")
def density_from_vp(vp):
    """
    The density that rocks with a P velocity have on average.

    By Brocher (2005, eq. 1). `vp_from_vs()` has an example.

    Parameters
    ----------
    vp : float or array_like
        P velocity in m/s, from 1500 to 8500.

    Returns
    -------
    numpy.ndarray or numpy.float64
        Density in kg/m³.

    Raises
    ------
    ValueError
        If a velocity is not finite and positive.

    Warns
    -----
    RiskySettingWarning
        If a velocity is outside 1500 to 8500 m/s.
    """
    return _relation(_DENSITY_FROM_VP, vp, "vp", 1500.0, 8500.0)


def is_layered(model) -> TypeGuard[pd.DataFrame]:
    """
    Whether ``model`` is a table, as 1D models are.

    The table is not yet checked (see `check_layered_model()`).

    Parameters
    ----------
    model : object
        Anything.

    Returns
    -------
    bool
        True for a `pandas.DataFrame`.
    """
    return isinstance(model, pd.DataFrame)


def _is_3d(model) -> TypeGuard[Spool]:
    """Whether ``model`` is a spool, as 3D models are."""
    return isinstance(model, Spool)


def _layers(model) -> pd.DataFrame:
    """``model``, a table of layers: ``TypeError`` for anything but a table,
    ``ValueError`` for a TauP profile."""
    if not is_layered(model):
        raise TypeError(
            "a 1D velocity model is a table (pandas.DataFrame) with a row for each "
            "layer, as seis.core.velocity.layered_model() makes it, not "
            f"{type(model).__name__}"
        )
    if _PROFILE_COLUMN in model.columns:
        raise ValueError(
            f"a table with a column {_PROFILE_COLUMN} is a TauP profile, whose "
            "velocities are linear between its points, not a model of constant "
            "layers: seis.core.velocity.layered_model_from_profile() cuts it into "
            "layers"
        )
    return model


def _check_metres(vp: np.ndarray, name: str = "velocity_model.vp") -> None:
    """Refuse P velocities that are all below 50: km/s, not m/s. None, or one
    that is not positive, is another fault, which the caller refuses."""
    if vp.size and vp.min() > 0 and (fastest := vp.max()) < _SLOWEST_VP:
        raise ValueError(f"{name}: must be in m/s, got at most {fastest:g} (km/s?)")


def _check_density(density: np.ndarray, name: str = "density") -> None:
    """`_check_metres()` of densities: all below 50 are in g/cm³, not kg/m³."""
    if density.size and density.min() > 0 and (most := density.max()) < _LEAST_DENSITY:
        raise ValueError(
            f"{name}: must be in kg/m³ (2700, not 2.7), got at most {most:g}"
        )


def check_layered_model(model) -> pd.DataFrame:
    """
    Check a 1D velocity model and return it.

    A 1D model is a table with the columns ``depth``, ``vp`` and ``vs``,
    optionally ``density``, ``qp`` and ``qs``, at least one layer, finite
    values (``qp`` and ``qs`` may be ``inf``), strictly increasing depths,
    positive properties, ``vs`` below ``vp``, and somewhere a ``vp`` of 50 m/s
    or more (less is a model in km/s) and a ``density`` of 50 kg/m³ or more
    (less is one in g/cm³). Depths in km cannot be told from
    thin layers and are not refused. Other columns are ignored,
    but one named ``discontinuity`` makes the table a TauP profile, which is
    refused.

    Parameters
    ----------
    model : pandas.DataFrame
        The model to check.

    Returns
    -------
    pandas.DataFrame
        A new table of these columns, float64 and in this order, with rows
        numbered from 0 and ``attrs["name"]`` (``"seis"`` if ``model`` has no
        name).

    Raises
    ------
    TypeError
        If ``model`` is not a table.
    ValueError
        Saying what is wrong, if the table is not a valid 1D model.
    """
    model = _layers(model)
    names = [c for c in (*_LAYER_COLUMNS, *_OPTIONAL_LAYER_COLUMNS) if c in model]
    if not set(_LAYER_COLUMNS) <= set(names):
        raise ValueError(
            "a 1D velocity model has the columns depth, vp and vs, and may have "
            f"density, qp and qs; this table has {list(model.columns)}"
        )
    if not len(model):
        raise ValueError("a 1D velocity model needs at least one layer")
    columns = {n: _floats(model[n].to_numpy(), n) for n in names}
    depth, vp, vs = (columns[n] for n in _LAYER_COLUMNS)
    if any(
        np.isnan(a).any() or (n not in ("qp", "qs") and np.isinf(a).any())
        for n, a in columns.items()
    ):
        raise ValueError("velocity model values must be finite (qp and qs may be inf)")
    if np.any(np.diff(depth) <= 0):
        raise ValueError("layer depths must be strictly increasing")
    if np.any(vp <= 0) or np.any(vs <= 0):
        raise ValueError("velocities: must be positive")
    _check_metres(vp)
    if np.any(vs >= vp):
        raise ValueError("vs: must be smaller than vp in every layer")
    for n in names[3:]:
        if np.any(columns[n] <= 0):
            raise ValueError(f"{n}: must be positive")
    if "density" in columns:
        _check_density(columns["density"])
    out = pd.DataFrame(columns)
    out.attrs["name"] = model.attrs.get("name", "seis")
    return out


def _floats(values: np.ndarray, name: str) -> np.ndarray:
    """``values`` as contiguous float64 (themselves if they are): real
    numbers only (Python objects that are such numbers included, text not)."""
    if values.dtype.kind == "O" and not any(isinstance(v, str) for v in values):
        with contextlib.suppress(TypeError, ValueError):  # (refused below)
            values = np.array(values.tolist(), dtype=np.float64)
    if values.dtype.kind not in "iuf":
        raise ValueError(
            f"1D velocity model {name} must be real numbers, not {values.dtype}"
        )
    return np.ascontiguousarray(values, dtype=np.float64)


def check_velocity_model(model, *, cubic: bool = False) -> pd.DataFrame | Spool:
    """
    Check a 1D or a 3D velocity model and return it.

    A table is checked by `check_layered_model()`, a spool of grids by
    `check_velocity_grid()`.

    Parameters
    ----------
    model : pandas.DataFrame or seis.Spool
        A 1D model (`layered_model()`) or a 3D model (`velocity_grid()`).
    cubic : bool, default False
        Passed to `check_velocity_grid()` for a 3D model: require equal
        spacings on all axes. Not used for a 1D model.

    Returns
    -------
    pandas.DataFrame or seis.Spool
        The model, as the check of its kind returns it.

    Raises
    ------
    TypeError
        If ``model`` is neither.
    ValueError
        Saying what is wrong, if it is not a valid model.
    """
    if is_layered(model):
        return check_layered_model(model)
    if _is_3d(model):
        return check_velocity_grid(model, cubic=cubic)
    raise TypeError(
        "a velocity model is a table of layers (a pandas.DataFrame, "
        "seis.core.velocity.layered_model()) or a spool of 3D grids ("
        f"seis.core.velocity.velocity_grid()), not {type(model).__name__}"
    )


def _velocities(model: pd.DataFrame, wave: str) -> np.ndarray:
    """The ``vp`` or ``vs`` values of ``wave`` (``"P"`` or ``"S"``,
    case-insensitive; anything else raises ``ValueError``)."""
    name = {"P": "vp", "S": "vs"}.get(wave.upper() if isinstance(wave, str) else "")
    if name is None:
        raise ValueError(f"wave: must be 'P' or 'S' (case-insensitive), got {wave!r}")
    return model[name].to_numpy()


def _velocity_at(model: pd.DataFrame, depth, wave: str) -> np.ndarray:
    """`velocity_at()` of a checked model."""
    vel = _velocities(model, wave)
    idx = np.searchsorted(
        model["depth"].to_numpy(), np.asarray(depth, dtype=float), side="right"
    )
    return vel[np.clip(idx - 1, 0, len(vel) - 1)]


def layer_nodes(
    model: pd.DataFrame, bottom: float, wave: str = "P"
) -> tuple[np.ndarray, np.ndarray]:
    """
    The layers of a 1D model as the points of a piecewise-linear profile.

    Such profiles are used by programs that interpolate between points.
    Interfaces appear as two points at the same depth; the half-space extends
    to ``bottom``.

    Parameters
    ----------
    model : pandas.DataFrame
        A 1D velocity model (checked by `check_layered_model()`).
    bottom : float
        Depth in m the half-space extends to; must be below its top.
    wave : str, default "P"
        ``"P"`` or ``"S"`` (case-insensitive): the velocities to use.

    Returns
    -------
    depth : numpy.ndarray
        Depths of the points in m, a new array.
    velocity : numpy.ndarray
        Velocities of the points in m/s, a new array.

    Raises
    ------
    ValueError
        If ``bottom`` is not below the top of the half-space, the model is
        not valid or ``wave`` is not P or S.
    """
    return _nodes(check_layered_model(model), bottom, wave)


def _nodes(model: pd.DataFrame, bottom: float, wave: str):
    """`layer_nodes()` of a checked model, or of one in other units."""
    vel = _velocities(model, wave)
    top = model["depth"].to_numpy()
    if bottom <= top[-1]:
        raise ValueError("bottom: must be below the top of the half-space")
    depths, values = [], []
    tops = [*top, bottom]
    for i, v in enumerate(vel):
        depths += [tops[i], tops[i + 1]]
        values += [v, v]
    return np.array(depths), np.array(values)


def velocity_at(model: pd.DataFrame, depth, wave: str = "P") -> np.ndarray:
    """
    The P or S velocity of a 1D model at the given depths.

    The velocity at a depth is that of the layer whose top is the deepest above
    or at it; depths above the model take the first layer's velocity.

    Parameters
    ----------
    model : pandas.DataFrame
        A 1D velocity model (checked by `check_layered_model()`).
    depth : float or array_like
        Depth(s) in m.
    wave : str, default "P"
        ``"P"`` or ``"S"`` (case-insensitive): the velocity to return.

    Returns
    -------
    numpy.ndarray or numpy.float64
        The velocities in m/s, of the shape of ``depth``; a scalar for a
        scalar ``depth``.

    Raises
    ------
    ValueError
        If the model is not valid or ``wave`` is not P or S.
    """
    return _velocity_at(check_layered_model(model), depth, wave)


def layered_to_grid(
    model: pd.DataFrame, x, y, depth, projection, *, spacing=None
) -> Spool:
    """
    A 1D model sampled onto a 3D model grid (`velocity_grid()`).

    Each node holds the velocity at the centre of its cell
    (``depth + spacing / 2``), so the grid is the one NonLinLoc's Vel2Grid
    makes of this model.

    Parameters
    ----------
    model : pandas.DataFrame
        A 1D velocity model (checked by `check_layered_model()`).
    x : array_like
        Evenly spaced x node coordinates in m.
    y : array_like
        Evenly spaced y node coordinates in m.
    depth : array_like
        Evenly spaced depth node coordinates in m.
    projection : seis.core.proj.Projection or str
        The frame of x and y: a `~~seis.core.proj.Projection` or its text.
    spacing : float or sequence of float, optional
        Node spacing in m, one value or three (x, y, depth); needed only for
        an axis of one node.

    Returns
    -------
    seis.Spool
        A 3D velocity model with ``vp`` and ``vs``, as `velocity_grid()`
        returns it.

    Raises
    ------
    ValueError
        If an axis is not finite, increasing and evenly spaced, an axis of one
        node has no spacing, the projection is missing, or the model is not
        valid.
    """
    model = check_layered_model(model)
    origin, spacing, shape = _axes(x, y, depth, spacing)
    dz = spacing[2]
    steps = np.full(shape[2], dz)
    steps[0] = origin[2] + dz / 2
    # accumulated as Vel2Grid steps its depth, so the values match it bit for bit
    centres = np.add.accumulate(steps)
    vp, vs = (
        np.ascontiguousarray(np.broadcast_to(_velocity_at(model, centres, wave), shape))
        for wave in ("P", "S")
    )
    return _model(vp, vs, origin, spacing, projection)


def _axis(name: str, values, spacing: float | None) -> tuple[float, float, int]:
    c = np.asarray(values, dtype=np.float64)
    if c.ndim != 1 or len(c) == 0 or not np.all(np.isfinite(c)):
        raise ValueError(f"{name}: must be 1-D finite node coordinates (m)")
    if spacing is None:
        if len(c) < 2:
            raise ValueError(f"{name} has one node; give its spacing")
        spacing = (c[-1] - c[0]) / (len(c) - 1)
    if not spacing > 0:
        raise ValueError(f"{name}: must increase")
    if not evenly_spaced(c, spacing):
        raise ValueError(f"{name}: must be evenly spaced")
    return float(c[0]), float(spacing), len(c)


def _axes(x, y, depth, spacing):
    if spacing is None or np.ndim(spacing) == 0:
        spacing = (spacing,) * 3
    if len(spacing) != 3:
        raise ValueError("spacing: must be one value or three (x, y, depth)")
    axes = [
        _axis(n, v, None if s is None else float(s))
        for n, v, s in zip(("x", "y", "depth"), (x, y, depth), spacing, strict=True)
    ]
    origin, spacing, shape = zip(*axes, strict=True)
    return origin, spacing, shape


def _model(vp, vs, origin, spacing, projection) -> Spool:
    projection = as_projection(projection)
    if projection is None:
        raise ValueError(
            "a 3D velocity model needs a projection (the frame of x and y)"
        )
    grids = [
        make_grid(
            values,
            origin=origin,
            spacing=spacing,
            grid_type="VELOCITY_METERS",
            projection=projection,
            quantity=quantity,
        )
        for quantity, values in (("vp", vp), ("vs", vs))
        if values is not None
    ]
    return check_velocity_grid(Spool(grids))


def velocity_grid(vp, vs=None, *, x, y, depth, projection, spacing=None) -> Spool:
    """
    A 3D velocity model on evenly spaced nodes.

    Values are cell values: the value at node ``(i, j, k)`` is the velocity
    of the cell that extends from it in +x, +y and +depth (NonLinLoc's
    convention), so ``vp[:, :, 0]`` with ``depth = [0, 1000, ...]`` is the
    velocity between 0 and 1000 m depth.

    Parameters
    ----------
    vp : array_like
        P velocities in m/s, an array of shape ``(len(x), len(y), len(depth))``,
        used without a copy.
    vs : array_like or float, optional
        S velocities in m/s, an array of the shape of ``vp``, used without a
        copy; or a single Vp/Vs ratio (finite and above 1); or None for a
        P-only model.
    x : array_like
        Evenly spaced x node coordinates in m, east in the frame of
        ``projection``.
    y : array_like
        Evenly spaced y node coordinates in m, north in the frame of
        ``projection``.
    depth : array_like
        Evenly spaced depth node coordinates in m below sea level.
    projection : seis.core.proj.Projection or str
        The frame of x and y: a `~~seis.core.proj.Projection` or its text.
    spacing : float or sequence of float, optional
        Node spacing in m, one value or three (x, y, depth); needed only for
        an axis of one node.

    Returns
    -------
    seis.Spool
        A grid of ``vp`` (and one of ``vs``) on the dims ``("x", "y",
        "depth")`` (see `seis.core.grid`), named by their attr ``quantity``
        and checked by `check_velocity_grid()`.

    Raises
    ------
    ValueError
        If an axis is not finite, increasing and evenly spaced, an axis of one
        node has no spacing, an array's shape does not match the axes, the
        Vp/Vs ratio is not finite and above 1, the projection is missing, or
        the model is not valid.
    """
    origin, spacing, shape = _axes(x, y, depth, spacing)
    vp = np.asarray(vp)
    if vs is not None and np.ndim(vs) == 0:
        ratio = float(vs)
        if not (math.isfinite(ratio) and ratio > 1):
            raise ValueError(f"a Vp/Vs ratio must be finite and above 1, not {vs!r}")
        vs = vp / ratio
    for name, v in (("vp", vp), ("vs", vs)):
        if v is not None and np.shape(v) != shape:
            raise ValueError(f"{name} has shape {np.shape(v)}; the axes give {shape}")
    vs = None if vs is None else np.asarray(vs)
    return _model(vp, vs, origin, spacing, projection)


def grids_of(model: Spool) -> dict[str, Patch]:
    """The grids of a 3D model by quantity, ``vp`` and perhaps ``vs``."""
    grids = {str(grid.attrs.get("quantity")): grid for grid in model}
    if len(grids) != len(model) or set(grids) not in ({"vp"}, {"vp", "vs"}):
        names = [grid.attrs.get("quantity") for grid in model]
        raise ValueError(
            "a 3D velocity model is a spool of a vp grid and at most one vs grid, "
            f"named by their attr quantity; this one holds {names}"
        )
    return grids


def check_velocity_grid(model, *, cubic: bool = False) -> Spool:
    """
    Check a 3D velocity model and return it.

    A 3D model is a spool of a ``vp`` and an optional ``vs`` grid
    (`seis.core.grid.check_grid()`, grid type ``VELOCITY_METERS`` or
    ``VELOCITY``, both m/s), named by their attr ``quantity``, of one
    geometry and one projection, with finite positive velocities, ``vs``
    below ``vp`` and a ``vp`` of 50 m/s or more somewhere (less is a model in
    km/s).

    Parameters
    ----------
    model : seis.Spool
        The model to check.
    cubic : bool, default False
        Require all three spacings to be equal (NonLinLoc's travel-time
        solvers need cubic cells).

    Returns
    -------
    seis.Spool
        ``model`` itself.

    Raises
    ------
    ValueError
        Saying what is wrong, also if ``model`` is not a spool.
    """
    if not isinstance(model, Spool):
        raise ValueError(
            "a 3D velocity model is a seis.Spool of vp (and vs) grids, as "
            f"seis.core.velocity.velocity_grid() makes it, not {type(model).__name__}"
        )
    grids = grids_of(model)
    vp = grids["vp"]
    for name, grid in grids.items():
        if grid.attrs.get("grid_type") not in ("VELOCITY_METERS", "VELOCITY"):
            raise ValueError(
                f"{name}: must be a VELOCITY_METERS or VELOCITY grid (m/s)"
            )
        if geometry(grid) != geometry(vp):
            raise ValueError("vp and vs must have the same geometry")
        if projection_of(grid) is None or projection_of(grid) != projection_of(vp):
            raise ValueError(
                "the grids of a 3D velocity model need one projection (the frame of "
                "x and y), in their attr projection"
            )
        if not np.all(np.isfinite(grid.data)) or not np.all(grid.data > 0):
            raise ValueError(f"{name}: must be finite and positive")
    _check_metres(vp.data)
    if "vs" in grids and not np.all(grids["vs"].data < vp.data):
        raise ValueError("vs: must be smaller than vp everywhere")
    spacing = geometry(vp)[1]
    if cubic and not (spacing[0] == spacing[1] == spacing[2]):
        raise ValueError(f"the model needs equal spacings on all axes, not {spacing}")
    return model


def require_1d(velocity_model, program: str, alternative: str) -> None:
    """
    Refuse a 3D velocity model given to a program that supports 1D models only.

    Anything but a spool, as 3D models are, passes; the program checks it.

    Parameters
    ----------
    velocity_model : object
        The velocity model given to the program.
    program : str
        The program's name, which starts the error message.
    alternative : str
        What to use instead, which ends the error message.

    Raises
    ------
    ValueError
        ``"<program> supports 1D velocity models only; <alternative>"`` for a
        3D model.
    """
    if _is_3d(velocity_model):
        raise ValueError(f"{program} supports 1D velocity models only; {alternative}")


def _read_1d(velocity_model, program: str, alternative: str):
    """The 1D model given to ``program``, read if it is a path and not yet
    checked; a 3D model is refused (`require_1d()`)."""
    from seis.io import as_velocity_model

    model = as_velocity_model(velocity_model, program=program, only_1d=alternative)
    require_1d(model, program, alternative)
    return model


def _checked_1d(velocity_model, program: str, alternative: str) -> pd.DataFrame:
    """The 1D model given to ``program`` as a table or a path, checked
    (`check_layered_model()`); a 3D model is refused (`require_1d()`)."""
    return check_layered_model(_read_1d(velocity_model, program, alternative))


def _with_depth(layers: pd.DataFrame) -> pd.DataFrame:
    """A table with a row per layer, their tops as ``depth``: it may call them
    ``top``, as the tables of `seis.greens` do."""
    if "top" in layers.columns and "depth" in layers.columns:
        raise ValueError("the tops of the layers are depth or top, not both")
    return layers.rename(columns={"top": "depth"})


def _with_vs(layers: pd.DataFrame, vp_vs_ratio: float | None) -> pd.DataFrame:
    """A table of layers with its S velocities: ``vp`` over ``vp_vs_ratio`` where
    it has no ``vs``; ``ValueError`` for neither and for both."""
    require_columns(layers, ("depth", "vp"), "velocity_model")
    if "vs" in layers:
        if vp_vs_ratio is not None:
            raise ValueError(
                "velocity_model: the table has its own S velocities (vs): give no "
                "vp_vs_ratio"
            )
        return layers
    if vp_vs_ratio is None:
        raise ValueError("the velocity model has no vs: give vp_vs_ratio")
    return layers.assign(vs=layers["vp"] / float(vp_vs_ratio))


def _layer_table(velocity_model, columns, *, program: str) -> pd.DataFrame:
    """The ``columns`` (float64) of a layered model, a table or a file of
    one, for a program that needs more than ``vp`` and ``vs``. The tops of
    the layers are ``depth`` or ``top``, and named as in ``columns`` in the
    result. The program checks the values, but for their units."""
    model = _with_depth(
        _layers(_read_1d(velocity_model, program, "give a layered model"))
    )
    if "top" in columns:
        model = model.rename(columns={"depth": "top"})
    missing = [c for c in columns if c not in model.columns]
    if missing:
        raise ValueError(
            f"velocity_model: {program} needs {', '.join(columns)}; it has no "
            f"{', '.join(missing)} (layered_model() takes density= in kg/m³, qp= "
            "and qs=, inf for no attenuation; a table or file has a column of each)"
        )
    out = pd.DataFrame({c: model[c].to_numpy(dtype=np.float64) for c in columns})
    if "vp" in columns:
        _check_metres(out["vp"].to_numpy())
    if "density" in columns:
        _check_density(out["density"].to_numpy())
    return out
