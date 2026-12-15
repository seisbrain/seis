"""
Velocity models as :class:`xarray.Dataset`: one-dimensional layered models
(:func:`layered_model`) and three-dimensional model grids
(:func:`velocity_grid`). The two are the same type and differ only in
their dims; :func:`check_velocity_model` checks either.

A 1D model has ``vp`` and ``vs`` (km/s, float64) on the single dim
``("depth",)``, whose coordinate is the top of each layer (km below sea
level, strictly increasing; the last layer is the half-space), and
``attrs["name"]``, a short name used in program input files (default
``"aseis"``)::

    >>> from aseis.core import velocity
    >>> model = velocity.layered_model([0.0, 4.0], [5.0, 6.0], [2.9, 3.5])
    >>> model.sizes["depth"], float(model.vp[1])
    (2, 6.0)

It is plain xarray: ``model.to_dataframe()`` is its table,
``model.vp / model.vs`` its Vp/Vs ratios, ``model.sizes["depth"]`` its
number of layers.

A 3D model has ``vp`` and optionally ``vs`` (km/s) on dims
``("x", "y", "depth")`` (see :mod:`aseis.core.grid`) and a ``projection``
attr, the frame of x and y. Its values are cell values, as NonLinLoc's
Vel2Grid writes them: the value at node ``(i, j, k)`` is the velocity of
the cell that extends from that node in +x, +y and +depth. For example,
``vp[0, 0, 0]`` of a grid with origin depth 0 and spacing 1 km is the
velocity between 0 and 1 km depth.

Both read the same way along depth: a value applies from its depth
downward, a layer from its top and a 3D cell from its node.
"""

from __future__ import annotations

import math
from typing import TypeGuard

import numpy as np
import pandas as pd
import xarray as xr

from aseis.core.grid import evenly_spaced, geometry, make_grid
from aseis.core.proj import Projection, as_projection

__all__ = [
    "check_layered_model",
    "check_velocity_grid",
    "check_velocity_model",
    "is_layered",
    "layer_nodes",
    "layered_model",
    "layered_model_from_profile",
    "layered_model_from_table",
    "layered_model_from_vp_vs",
    "layered_to_grid",
    "require_1d",
    "velocity_at",
    "velocity_grid",
]

#: The variables of a 1D model.
_LAYER_VARIABLES = ("vp", "vs")


def layered_model(depth, vp, vs, *, name: str = "aseis") -> xr.Dataset:
    """
    A 1D model of constant-velocity layers over a half-space, checked by
    :func:`check_layered_model`.

    Parameters
    ----------
    depth
        Depth of the top of each layer in km, positive down and strictly
        increasing. The last layer is the half-space.
    vp
        P velocity of each layer in km/s.
    vs
        S velocity of each layer in km/s.
    name
        A short model name used in program input files.

    Returns
    -------
    xarray.Dataset
        ``vp`` and ``vs`` on the dim ``depth``. float64 arrays are used
        without a copy (the ``depth`` coordinate is copied into its index).

    Examples
    --------
    >>> from aseis.core import velocity
    >>> model = velocity.layered_model(
    ...     [0.0, 4.0, 15.0], [5.0, 6.0, 6.6], [2.9, 3.5, 3.8], name="crust"
    ... )
    >>> float(model.vp.sel(depth=4.0)), model.attrs["name"]
    (6.0, 'crust')
    """
    arrays = [
        _floats(np.atleast_1d(np.asarray(v)), n)
        for v, n in zip((depth, vp, vs), ("depth", "vp", "vs"), strict=True)
    ]
    if any(a.ndim != 1 for a in arrays):
        raise ValueError("depth, vp and vs must be one-dimensional")
    depth, vp, vs = arrays
    if not (len(depth) == len(vp) == len(vs)) or len(depth) == 0:
        raise ValueError("depth, vp and vs must be non-empty and equally long")
    model = xr.Dataset(
        {"vp": ("depth", vp), "vs": ("depth", vs)},
        coords={"depth": depth},
        attrs={"name": str(name)},
    )
    return check_layered_model(model)


def layered_model_from_vp_vs(
    depth, vp, vp_vs=1.73, *, name: str = "aseis"
) -> xr.Dataset:
    """A :func:`layered_model` of P velocities and a Vp/Vs ratio (one value
    or one per layer): ``vs = vp / vp_vs``."""
    vp = _floats(np.atleast_1d(np.asarray(vp)), "vp")
    ratio = _floats(np.asarray(vp_vs), "vp_vs")
    return layered_model(depth, vp, vp / ratio, name=name)


def layered_model_from_table(df: pd.DataFrame, *, name: str = "aseis") -> xr.Dataset:
    """A :func:`layered_model` of a DataFrame with ``depth``, ``vp`` and
    ``vs`` columns, one row per layer (the inverse of
    ``model.to_dataframe().reset_index()``)."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"a velocity table is a pandas DataFrame, not {type(df).__name__}"
        )
    missing = {"depth", "vp", "vs"} - set(df.columns)
    if missing:
        raise ValueError(f"velocity DataFrame is missing columns {sorted(missing)}")
    return layered_model(
        df["depth"].to_numpy(), df["vp"].to_numpy(), df["vs"].to_numpy(), name=name
    )


def layered_model_from_profile(
    depth, vp, vs, *, gradient_step: float, name: str = "aseis"
) -> xr.Dataset:
    """
    A :func:`layered_model` of a piecewise-linear profile: points
    ``(depth, vp, vs)`` (km, km/s) with depths that do not decrease,
    velocities linear between points at different depths, an interface
    where two points share a depth, and the last point's velocities
    continuing below it as the half-space.

    A velocity gradient becomes layers of at most ``gradient_step`` km,
    each at the velocity at its middle (the mean over the layer); two points
    at different depths with the same velocities make one layer, and
    neighbouring layers with the same velocities are merged. This is how
    a GrowClust velocity model file (:func:`aseis.growclust.io.read_velocity_model`)
    and a NonLinLoc ``LAYER`` model with gradients
    (:func:`aseis.io.read_velocity_model`) become constant layers.
    """
    depth, vp, vs = (
        _floats(np.atleast_1d(np.asarray(v)), n)
        for v, n in zip((depth, vp, vs), ("depth", "vp", "vs"), strict=True)
    )
    if not gradient_step > 0:
        raise ValueError(f"gradient_step must be positive, got {gradient_step}")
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


def is_layered(model) -> TypeGuard[xr.Dataset]:
    """Whether ``model`` is a Dataset on the single dim ``depth`` (a 1D
    model, not yet checked)."""
    return isinstance(model, xr.Dataset) and tuple(model.dims) == ("depth",)


def check_layered_model(model) -> xr.Dataset:
    """
    Check a 1D velocity model and return it: an :class:`xarray.Dataset`
    with ``vp`` and ``vs`` (and nothing else) on the single dim ``depth``,
    a ``depth`` coordinate, at least one layer, finite values, strictly
    increasing depths, positive velocities and ``vs`` below ``vp``.
    ``TypeError`` for anything but a Dataset, ``ValueError`` saying what
    is wrong otherwise.

    The model is returned as given when its ``depth``, ``vp`` and ``vs``
    are float64 and contiguous (so their buffers reach the programs
    without a copy); otherwise as a converted copy.
    """
    if not isinstance(model, xr.Dataset):
        raise TypeError(
            "a 1D velocity model is an xarray.Dataset with vp and vs on the dim "
            f"depth (aseis.core.velocity.layered_model), not {type(model).__name__}"
        )
    names = sorted(map(str, model.data_vars))
    if names != sorted(_LAYER_VARIABLES):
        raise ValueError(f"a 1D velocity model has variables vp and vs, not {names}")
    dims = [tuple(model.dims), *(model[n].dims for n in _LAYER_VARIABLES)]
    if any(d != ("depth",) for d in dims):
        raise ValueError(
            "a 1D velocity model has vp and vs on the single dim depth, not "
            f"{dict(zip(('model', *_LAYER_VARIABLES), dims, strict=True))}"
        )
    if "depth" not in model.coords:
        raise ValueError(
            "a 1D velocity model needs a depth coordinate (layer tops, km)"
        )
    if model.sizes["depth"] == 0:
        raise ValueError("a 1D velocity model needs at least one layer")
    names = ("depth", *_LAYER_VARIABLES)
    given = [model[n].values for n in names]
    depth, vp, vs = checked = [_floats(a, n) for a, n in zip(given, names, strict=True)]
    if not all(np.all(np.isfinite(a)) for a in checked):
        raise ValueError("velocity model values must be finite")
    if np.any(np.diff(depth) <= 0):
        raise ValueError("layer depths must be strictly increasing")
    if np.any(vp <= 0) or np.any(vs <= 0):
        raise ValueError("velocities must be positive")
    if np.any(vs >= vp):
        raise ValueError("vs must be smaller than vp in every layer")
    if "name" in model.attrs and all(
        a is b for a, b in zip(given, checked, strict=True)
    ):
        return model  # (float64 and contiguous: nothing was converted)
    # a shallow copy: the arrays that need no conversion stay as they are
    out = model.copy(deep=False)
    if checked[0] is not given[0]:
        out = out.assign_coords(depth=("depth", depth, model["depth"].attrs))
    for n, a, b in zip(names[1:], given[1:], checked[1:], strict=True):
        if a is not b:
            out[n] = ("depth", b, model[n].attrs)
    out.attrs.setdefault("name", "aseis")
    return out


def _floats(values: np.ndarray, name: str) -> np.ndarray:
    """``values`` as contiguous float64 (themselves if they are): real
    numbers only (Python objects that are such numbers included)."""
    if values.dtype.kind == "O":
        try:
            values = np.array(values.tolist(), dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"1D velocity model {name} must be real numbers: {e}"
            ) from e
    if values.dtype.kind not in "iuf":
        raise ValueError(
            f"1D velocity model {name} must be real numbers, not {values.dtype}"
        )
    return np.ascontiguousarray(values, dtype=np.float64)


def check_velocity_model(model, *, cubic: bool = False) -> xr.Dataset:
    """
    Check a 1D or a 3D velocity model and return it: a Dataset on the dim
    ``depth`` alone by :func:`check_layered_model`, any other Dataset by
    :func:`check_velocity_grid` (``cubic`` applies to it).
    ``TypeError`` for anything but a Dataset.
    """
    if not isinstance(model, xr.Dataset):
        raise TypeError(
            "a velocity model is an xarray.Dataset: 1D (aseis.core.velocity."
            "layered_model) or 3D (aseis.core.velocity.velocity_grid), not "
            f"{type(model).__name__}"
        )
    if is_layered(model):
        return check_layered_model(model)
    return check_velocity_grid(model, cubic=cubic)


def _velocities(model: xr.Dataset, wave: str) -> np.ndarray:
    return model["vp" if wave.upper() == "P" else "vs"].values


def _velocity_at(model: xr.Dataset, depth, wave: str) -> np.ndarray:
    """:func:`velocity_at` of a checked model."""
    vel = _velocities(model, wave)
    idx = np.searchsorted(
        model["depth"].values, np.asarray(depth, dtype=float), side="right"
    )
    return vel[np.clip(idx - 1, 0, len(vel) - 1)]


def layer_nodes(
    model: xr.Dataset, bottom: float, wave: str = "P"
) -> tuple[np.ndarray, np.ndarray]:
    """
    ``(depth, velocity)`` points (two new arrays, km and km/s) describing
    the layers of a 1D ``model`` as a piecewise-linear profile, as used by
    programs that interpolate between points. Interfaces appear as two
    points at the same depth; the half-space extends to ``bottom`` km.
    """
    model = check_layered_model(model)
    vel = _velocities(model, wave)
    top = model["depth"].values
    if bottom <= top[-1]:
        raise ValueError("bottom must be below the top of the half-space")
    depths, values = [], []
    tops = [*top, bottom]
    for i, v in enumerate(vel):
        depths += [tops[i], tops[i + 1]]
        values += [v, v]
    return np.array(depths), np.array(values)


def velocity_at(model: xr.Dataset, depth, wave: str = "P") -> np.ndarray:
    """The ``wave`` (``"P"`` or ``"S"``) velocity of a 1D ``model`` at the
    given depth(s) in km: that of the layer whose top is the deepest above
    or at each depth (the first layer above the model)."""
    return _velocity_at(check_layered_model(model), depth, wave)


def layered_to_grid(
    model: xr.Dataset, x, y, depth, projection, *, spacing=None
) -> xr.Dataset:
    """
    A 1D ``model`` sampled onto a 3D model grid (:func:`velocity_grid`):
    ``x``, ``y`` and ``depth`` are the evenly spaced node coordinates (km)
    and ``projection`` the frame of x and y. Each node holds the velocity
    at the centre of its cell (``depth + spacing / 2``), so the grid is
    the one NonLinLoc's Vel2Grid makes of this model. ``spacing`` (km, one
    value or three) is needed only for an axis of one node.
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
    return _dataset(vp, vs, origin, spacing, projection)


def _axis(name: str, values, spacing: float | None) -> tuple[float, float, int]:
    c = np.asarray(values, dtype=np.float64)
    if c.ndim != 1 or len(c) == 0 or not np.all(np.isfinite(c)):
        raise ValueError(f"{name} must be 1-D finite node coordinates (km)")
    if spacing is None:
        if len(c) < 2:
            raise ValueError(f"{name} has one node; give its spacing")
        spacing = (c[-1] - c[0]) / (len(c) - 1)
    if not spacing > 0:
        raise ValueError(f"{name} must increase")
    if not evenly_spaced(c, spacing):
        raise ValueError(f"{name} must be evenly spaced")
    return float(c[0]), float(spacing), len(c)


def _axes(x, y, depth, spacing):
    if spacing is None or np.ndim(spacing) == 0:
        spacing = (spacing,) * 3
    if len(spacing) != 3:
        raise ValueError("spacing must be one value or three (x, y, depth)")
    axes = [
        _axis(n, v, None if s is None else float(s))
        for n, v, s in zip(("x", "y", "depth"), (x, y, depth), spacing, strict=True)
    ]
    origin, spacing, shape = zip(*axes, strict=True)
    return origin, spacing, shape


def _dataset(vp, vs, origin, spacing, projection) -> xr.Dataset:
    projection = as_projection(projection)
    if projection is None:
        raise ValueError(
            "a 3D velocity model needs a projection (the frame of x and y)"
        )
    variables = {"vp": vp} if vs is None else {"vp": vp, "vs": vs}
    grids = {
        name: make_grid(
            v,
            origin=origin,
            spacing=spacing,
            grid_type="VELOCITY",
            projection=projection,
        ).rename(name)
        for name, v in variables.items()
    }
    attrs = {"projection": projection.to_string()}
    if projection.transform is not None:
        attrs["nll_transform"] = projection.transform
    return check_velocity_grid(xr.Dataset(grids, attrs=attrs))


def velocity_grid(vp, vs=None, *, x, y, depth, projection, spacing=None) -> xr.Dataset:
    """
    A 3D velocity model: ``vp`` and ``vs`` (km/s) are arrays of shape
    ``(len(x), len(y), len(depth))``, used without a copy; ``vs`` may be a
    single Vp/Vs ratio instead, or None for a P-only model. ``x``, ``y`` and
    ``depth`` are the evenly spaced node coordinates (km; x east and y north
    in the frame of ``projection``, a :class:`~aseis.core.proj.Projection`
    or its text; depth below sea level). ``spacing`` (km) is needed only
    for an axis of one node.

    Values are cell values: the value at node ``(i, j, k)`` is the velocity
    of the cell that extends from it in +x, +y and +depth (NonLinLoc's
    convention), so ``vp[:, :, 0]`` with ``depth = [0, 1, ...]`` is the
    velocity between 0 and 1 km depth.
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
    return _dataset(vp, vs, origin, spacing, projection)


def check_velocity_grid(model, *, cubic: bool = False) -> xr.Dataset:
    """
    Check a 3D velocity model and return it: a Dataset with a ``vp`` and an
    optional ``vs`` grid (:func:`aseis.core.grid.check_grid`) of one
    geometry, with finite positive velocities, ``vs`` below ``vp``, and a
    ``projection`` attr. With ``cubic`` all three spacings must be equal
    (NonLinLoc's travel-time solvers need cubic cells).
    """
    if not isinstance(model, xr.Dataset):
        raise ValueError(
            f"a 3D velocity model is an xarray.Dataset with vp (and vs), not "
            f"{type(model).__name__}"
        )
    if "vp" not in model.data_vars:
        raise ValueError("a 3D velocity model needs a 'vp' variable")
    extra = set(model.data_vars) - {"vp", "vs"}
    if extra:
        raise ValueError(f"unknown velocity model variables {sorted(map(str, extra))}")
    text = model.attrs.get("projection")
    if not isinstance(text, str):
        raise ValueError(
            "a 3D velocity model needs attrs['projection'] (the frame of x and y)"
        )
    Projection.from_string(text)
    geos = []
    for name in model.data_vars:
        da = model[name]
        if da.attrs.get("grid_type") not in ("VELOCITY", None):
            raise ValueError(f"{name} must be a VELOCITY grid (km/s)")
        if "grid_type" not in da.attrs:
            da = da.assign_attrs(grid_type="VELOCITY")
        geos.append(geometry(da))
        if geos[-1] != geos[0]:
            raise ValueError("vp and vs must have the same geometry")
        values = da.data
        if not np.all(np.isfinite(values)) or not np.all(values > 0):
            raise ValueError(f"{name} must be finite and positive")
    if "vs" in model.data_vars and not np.all(model["vs"].data < model["vp"].data):
        raise ValueError("vs must be smaller than vp everywhere")
    spacing = geos[0][1]
    if cubic and not (spacing[0] == spacing[1] == spacing[2]):
        raise ValueError(f"the model needs equal spacings on all axes, not {spacing}")
    return model


def require_1d(velocity_model, program: str, alternative: str) -> None:
    """
    Refuse a velocity model that is a Dataset but not on the single dim
    ``depth`` (a 3D model) given to a program that supports 1D models
    only: ``ValueError("<program> supports 1D velocity models only;
    <alternative>")``. Anything else passes; the program checks it.
    """
    if isinstance(velocity_model, xr.Dataset) and not is_layered(velocity_model):
        raise ValueError(f"{program} supports 1D velocity models only; {alternative}")
