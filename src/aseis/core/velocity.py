"""
Velocity models: one-dimensional layered models (:class:`VelocityModel`)
and three-dimensional model grids (:func:`velocity_grid`).

A 3D model is an :class:`xarray.Dataset` with ``vp`` and optionally ``vs``
(km/s) on dims ``("x", "y", "depth")`` (see :mod:`aseis.core.grid`) and a
``projection`` attr, the frame of x and y. Its values are cell values, as
NonLinLoc's Vel2Grid writes them: the value at node ``(i, j, k)`` is the
velocity of the cell that extends from that node in +x, +y and +depth. For
example, ``vp[0, 0, 0]`` of a grid with origin depth 0 and spacing 1 km is
the velocity between 0 and 1 km depth.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from aseis.core.grid import evenly_spaced, geometry, make_grid
from aseis.core.proj import Projection, as_projection


@dataclass(frozen=True)
class VelocityModel:
    """
    A 1D model of constant-velocity layers over a half-space.

    Parameters
    ----------
    depth
        Depth of the top of each layer in km, positive down and increasing.
        The last layer is the half-space.
    vp
        P velocity of each layer in km/s.
    vs
        S velocity of each layer in km/s.
    name
        A short model name used in program input files.
    """

    depth: np.ndarray
    vp: np.ndarray
    vs: np.ndarray
    name: str = "aseis"

    def __post_init__(self):
        depth = np.atleast_1d(np.asarray(self.depth, dtype=float))
        vp = np.atleast_1d(np.asarray(self.vp, dtype=float))
        vs = np.atleast_1d(np.asarray(self.vs, dtype=float))
        if not (len(depth) == len(vp) == len(vs)) or len(depth) == 0:
            raise ValueError("depth, vp and vs must be non-empty and equally long")
        if np.any(np.diff(depth) <= 0):
            raise ValueError("layer depths must be strictly increasing")
        if np.any(vp <= 0) or np.any(vs <= 0):
            raise ValueError("velocities must be positive")
        if np.any(vs >= vp):
            raise ValueError("vs must be smaller than vp in every layer")
        if not np.all(np.isfinite(np.concatenate([depth, vp, vs]))):
            raise ValueError("velocity model values must be finite")
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "vp", vp)
        object.__setattr__(self, "vs", vs)

    @classmethod
    def from_vp_vs_ratio(
        cls,
        depth: Sequence[float],
        vp: Sequence[float],
        vp_vs: float | Sequence[float] = 1.73,
        name: str = "aseis",
    ) -> VelocityModel:
        """Create a model from P velocities and a Vp/Vs ratio (scalar or per layer)."""
        vp_array = np.asarray(vp, dtype=float)
        vs_array = vp_array / np.asarray(vp_vs, dtype=float)
        return cls(np.asarray(depth, dtype=float), vp_array, vs_array, name=name)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, name: str = "aseis") -> VelocityModel:
        """Create a model from a DataFrame with depth, vp and vs columns."""
        missing = {"depth", "vp", "vs"} - set(df.columns)
        if missing:
            raise ValueError(f"velocity DataFrame is missing columns {sorted(missing)}")
        return cls(df["depth"].values, df["vp"].values, df["vs"].values, name=name)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the model as a DataFrame with depth, vp and vs columns."""
        return pd.DataFrame({"depth": self.depth, "vp": self.vp, "vs": self.vs})

    def __len__(self) -> int:
        return len(self.depth)

    @property
    def vp_vs(self) -> np.ndarray:
        """Vp/Vs ratio of each layer."""
        return self.vp / self.vs

    def nodes(self, bottom: float, wave: str = "P") -> tuple[np.ndarray, np.ndarray]:
        """
        Return (depth, velocity) points describing the layers as a
        piecewise-linear profile, as used by programs that interpolate
        between points. Interfaces appear as two points at the same depth;
        the half-space extends to ``bottom`` km.
        """
        vel = self.vp if wave.upper() == "P" else self.vs
        if bottom <= self.depth[-1]:
            raise ValueError("bottom must be below the top of the half-space")
        depths, values = [], []
        tops = [*self.depth, bottom]
        for i, v in enumerate(vel):
            depths += [tops[i], tops[i + 1]]
            values += [v, v]
        return np.array(depths), np.array(values)

    def velocity_at(self, depth: float | np.ndarray, wave: str = "P") -> np.ndarray:
        """Return the velocity at the given depth(s) in km."""
        vel = self.vp if wave.upper() == "P" else self.vs
        idx = np.searchsorted(self.depth, np.asarray(depth, dtype=float), side="right")
        return vel[np.clip(idx - 1, 0, len(vel) - 1)]

    def to_grid(self, x, y, depth, projection, *, spacing=None) -> xr.Dataset:
        """
        The model sampled onto a 3D model grid (:func:`velocity_grid`):
        ``x``, ``y`` and ``depth`` are the evenly spaced node coordinates
        (km) and ``projection`` the frame of x and y. Each node holds the
        velocity at the centre of its cell (``depth + spacing / 2``), so
        the grid is the one NonLinLoc's Vel2Grid makes of this model.
        ``spacing`` (km, one value or three) is needed only for an axis of
        one node.
        """
        origin, spacing, shape = _axes(x, y, depth, spacing)
        dz = spacing[2]
        steps = np.full(shape[2], dz)
        steps[0] = origin[2] + dz / 2
        # accumulated as Vel2Grid steps its depth, so the values match it bit for bit
        centres = np.add.accumulate(steps)
        vp, vs = (
            np.ascontiguousarray(
                np.broadcast_to(self.velocity_at(centres, wave), shape)
            )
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
    Refuse a 3D velocity model (an :class:`xarray.Dataset`) given to a
    program that supports 1D models only: ``ValueError("<program>
    supports 1D velocity models only; <alternative>")``.
    """
    if isinstance(velocity_model, xr.Dataset):
        raise ValueError(f"{program} supports 1D velocity models only; {alternative}")
