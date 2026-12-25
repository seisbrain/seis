"""
The velocity model files of the programs, read as velocity models
(`seis.io.read_velocity_model()`) by each program's own parser.

Files of points whose velocities are linear between them (``growclust.vzmodel``,
``nonlinloc.layer`` with gradients, ``taup.nd`` and ``taup.tvel``) become layers
by `seis.core.velocity.layered_model_from_profile()`, which refuses gradients
without ``gradient_step``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from seis._patch import Patch, Spool
from seis._seis import growclust as _growclust
from seis._seis import hypoinverse as _hyp
from seis._seis import nonlinloc as _nll
from seis._seis import taup as _taup
from seis.core import grid as _grid
from seis.core.velocity import (
    layered_model,
    layered_model_from_profile,
    velocity_grid,
)
from seis.io._format import Format
from seis.io._grid import _header_path
from seis.io._source import Source, open_source

_KIND = ("velocity_model",)


# ------------------------------------------------------------- Hypoinverse


def _crh_layers(src: Source) -> tuple[np.ndarray, np.ndarray]:
    """The velocities (m/s) and tops (m) of a CRH file."""
    try:
        _, model = _hyp.read_crh(src.text())
    except ValueError as e:
        raise ValueError(f"{src.name}: not a CRH file: {e}") from e
    params = model.parameters()
    return params["velocity"], params["top"]


def _at(tops: np.ndarray, values: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """The value of the layer each depth is in (tops start at 0)."""
    return values[np.searchsorted(tops, depth, side="right") - 1]


def _read_crh(src: Source, kind: str, vp_vs_ratio=None, s_source=None) -> pd.DataFrame:
    if (vp_vs_ratio is None) == (s_source is None):
        raise ValueError(
            f"{src.name}: a Hypoinverse CRH file holds the layers of one wave; "
            "give vp_vs_ratio (S = P / vp_vs_ratio) or a second CRH file, with the "
            "layers of S, and not both"
        )
    vp, top = _crh_layers(src)
    if vp_vs_ratio is not None:
        return layered_model(top, vp, vp / float(vp_vs_ratio))
    vs, s_top = _crh_layers(open_source(s_source))
    # every top of either file (both start at 0): no velocity is changed
    tops = np.union1d(top, s_top)
    return layered_model(tops, _at(top, vp, tops), _at(s_top, vs, tops))


def _read_crt(src: Source, kind: str) -> pd.DataFrame:
    raise ValueError(
        f"{src.name}: a Hypoinverse CRT file is a travel-time table, not a "
        "velocity model; seis.locate.hypoinverse.locate takes it as a CrustModel "
        "(seis.locate.hypoinverse.io.read_crt)"
    )


# --------------------------------------------------------------- GrowClust


def _read_vzmodel(
    src: Source, kind: str, vp_vs_ratio=None, gradient_step=None
) -> pd.DataFrame:
    """The ``depth vp vs`` points (km, km/s) of a GrowClust model, linear between
    points at different depths. A Vs of 0 is none."""
    d = _growclust.parse_velocity_model(src.text(), src.name)
    depth, vp, vs = d["depth"], d["vp"], d["vs"]
    if np.any(vs == 0.0):
        if vp_vs_ratio is None:
            raise ValueError(
                f"{src.name}: it has no S velocities (0) at some depths: give "
                "vp_vs_ratio (S = P / vp_vs_ratio)"
            )
        vs = np.where(vs == 0.0, vp / float(vp_vs_ratio), vs)
    try:
        return layered_model_from_profile(depth, vp, vs, gradient_step=gradient_step)
    except ValueError as e:
        raise ValueError(f"{src.name}: {e}") from e


# --------------------------------------------------------------- NonLinLoc


#: Vel2Grid statements that change the model beyond its LAYERs (velmod.c
#: and Vel2Grid3D.c), and INCLUDE, whose file may hold more statements.
_NOT_LAYERS = frozenset(
    [
        "SURFACE",
        "ROUGH",
        "VGRID",
        "DISK",
        "SPHERE",
        "2DTO3DTRANS",
        "VERTEX",
        "EDGE",
        "POLYGON2",
        "POLYGON3",
        "SOLID",
        "VGINP",
        "INCLUDE",
    ]
)


def _statements(text: str) -> list[tuple[str, str]]:
    """The first token and the line of each statement of control-file text."""
    out = []
    for line in text.splitlines():
        head = line.split(maxsplit=1)[:1]
        if head:
            out.append((head[0], line))
    return out


def _layers(text: str) -> np.ndarray:
    """The ``(n, 7)`` LAYER array (depth, vp, its gradient, vs, its gradient,
    density, its gradient) of control-file text, at least one row; a
    statement that changes the model otherwise is refused, as the layers
    alone would not be the model."""
    statements = _statements(text)
    other = sorted({key for key, _ in statements if key in _NOT_LAYERS})
    if other:
        raise ValueError(
            f"it has {', '.join(other)} statements, which a 1D model of its "
            "LAYERs would drop: build the model grids with Vel2Grid and read "
            "those (nonlinloc.model)"
        )
    lines = [line for key, line in statements if key == "LAYER"]
    if not lines:
        raise ValueError("no LAYER statements")
    return _nll.control_layers("\n".join(lines))


def _read_layer(src: Source, kind: str, gradient_step=None) -> pd.DataFrame:
    try:
        layers = _layers(src.text())
    except ValueError as e:
        raise ValueError(f"{src.name}: no NonLinLoc LAYER model: {e}") from e
    depth, vp, vp_grad, vs, vs_grad = layers[:, :5].T
    if np.any(np.diff(depth) <= 0):  # (in a profile, equal depths are an interface)
        raise ValueError(f"{src.name}: the tops of its LAYERs must strictly increase")
    if vp_grad[-1] or vs_grad[-1]:
        raise ValueError(
            f"{src.name}: its last LAYER (the half-space) has a velocity gradient, "
            "which has no bottom to cut into layers"
        )
    # the profile of points: each layer's top and its bottom (the next top)
    thick = np.diff(depth)
    z = np.repeat(depth, 2)[1:]
    p = np.append(np.column_stack([vp[:-1], vp[:-1] + vp_grad[:-1] * thick]), vp[-1])
    s = np.append(np.column_stack([vs[:-1], vs[:-1] + vs_grad[:-1] * thick]), vs[-1])
    try:
        return layered_model_from_profile(z, p, s, gradient_step=gradient_step)
    except ValueError as e:
        raise ValueError(f"{src.name}: {e}") from e


#: NonLinLoc model grid types (``VELOCITY`` km/s, ``SLOWNESS`` s/km, ...)
#: and their conversion to m/s in place, on a float64 array the reader
#: owns (``d``: the cell size, m): the one place grid values become m/s.
_MODEL_TYPES = {
    "VELOCITY": lambda v, d: np.multiply(v, 1000.0, out=v),
    "VELOCITY_METERS": lambda v, d: v,
    "SLOWNESS": lambda v, d: np.divide(1000.0, v, out=v),
    "SLOW_LEN": lambda v, d: np.divide(d, v, out=v),
    "VEL2": lambda v, d: np.multiply(np.sqrt(v, out=v), 1000.0, out=v),
    "SLOW2": lambda v, d: np.divide(1000.0, np.sqrt(v, out=v), out=v),
    "SLOW2_METERS": lambda v, d: np.divide(1.0, np.sqrt(v, out=v), out=v),
}
_MODEL_NAME = re.compile(r"(.*)\.([PS])\.mod")


def model_roots(path: Path) -> dict[str, Path]:
    """
    The NonLinLoc model grid roots a path names: ``{"P": ..., "S": ...}``
    for ``<root>.P.mod`` and ``<root>.S.mod`` (either one's ``.hdr`` or
    ``.buf``, its root, or ``<root>``), those with a header only.
    """
    if path.suffix in (".hdr", ".buf"):
        path = path.with_suffix("")
    match = _MODEL_NAME.fullmatch(path.name)
    base = path.with_name(match.group(1)) if match else path
    roots = {w: base.with_name(f"{base.name}.{w}.mod") for w in ("P", "S")}
    return {w: r for w, r in roots.items() if _header_path(r).is_file()}


def _model_grid(root: Path) -> tuple[np.ndarray, Patch]:
    """The velocities (m/s) of the model grid at ``root``, and the grid."""
    # (read, not mapped: the model outlives no open file; in the file's
    # units, converted below in float64)
    grid = _grid._read_one(root, mmap=False, phase=None, file_units=True)
    grid_type = grid.attrs["grid_type"]
    convert = _MODEL_TYPES.get(grid_type)
    if convert is None:
        raise ValueError(
            f"{root} is a {grid_type} grid, not a velocity model grid "
            f"({', '.join(_MODEL_TYPES)})"
        )
    spacing = _grid.geometry(grid)[1]
    if grid_type == "SLOW_LEN" and len(set(spacing)) != 1:
        raise ValueError(f"{root}: a SLOW_LEN grid needs equal spacings, not {spacing}")
    values = grid.data
    if grid_type != "VELOCITY_METERS":
        # one float64 copy (the file's values are float32 or kept with the
        # grid), converted in place
        values = convert(values.astype(np.float64), spacing[0])
    return values, grid


def _read_model(src: Source, kind: str) -> Spool:
    path = src.require_path("a NonLinLoc model grid")
    roots = model_roots(path)
    if "P" not in roots:
        raise ValueError(f"{src.name}: no NonLinLoc P model grid (<root>.P.mod.hdr)")
    vp, grid = _model_grid(roots["P"])
    vs = None
    if "S" in roots:
        vs, s_grid = _model_grid(roots["S"])
        if _grid.geometry(s_grid) != _grid.geometry(grid) or s_grid.attrs.get(
            "projection"
        ) != grid.attrs.get("projection"):
            raise ValueError(
                f"{src.name}: the P and S model grids differ in nodes or projection"
            )
    try:
        return velocity_grid(
            vp,
            vs,
            x=grid.get_array("x"),
            y=grid.get_array("y"),
            depth=grid.get_array("depth"),
            projection=grid.attrs.get("projection"),
            grid_spacing=_grid.geometry(grid)[1],
        )
    except ValueError as e:
        raise ValueError(f"{src.name}: {e}") from e


# ------------------------------------------------------------------ HypoDD


def _read_hypodd_inp(src: Source, kind: str) -> pd.DataFrame:
    from seis.locate.hypodd.io import _velocity_model_of, read_hypodd_inp

    try:
        inp = read_hypodd_inp(text=src.text())
    except ValueError as e:
        raise ValueError(f"{src.name}: not a hypoDD.inp file: {e}") from e
    return _velocity_model_of(inp["velocity_model"], src.name)


# -------------------------------------------------------------------- TauP


def _taup_reader(parse):
    """The reader of a TauP model format, with ``parse`` its points."""

    def read(src: Source, kind: str, gradient_step=None) -> pd.DataFrame:
        try:
            points = parse(src.text())
        except ValueError as e:
            raise ValueError(f"{src.name}: not a TauP model: {e}") from e
        depth, vp, vs = points["depth"], points["vp"], points["vs"]
        if np.any(vs <= 0.0):
            z = float(depth[np.argmax(vs <= 0.0)])
            raise ValueError(
                f"{src.name}: a fluid layer (S velocity 0) at {z} m, which a 1D "
                "velocity model cannot hold; seis.taup reads the whole model "
                "(velocity_model=path), or cut the file above it"
            )
        from seis.taup.io import _name

        try:
            return layered_model_from_profile(
                depth, vp, vs, gradient_step=gradient_step, name=_name(src)
            )
        except ValueError as e:
            raise ValueError(f"{src.name}: {e}") from e

    return read


FORMATS = (
    Format(
        name="hypoinverse.crh",
        description="Hypoinverse CRH layered model (one wave: needs vp_vs_ratio or "
        "s_source)",
        reads=_KIND,
        writes=(),
        read=_read_crh,
        extensions=(".crh",),
        read_options=("vp_vs_ratio", "s_source"),
    ),
    Format(
        name="hypoinverse.crt",
        description="Hypoinverse CRT travel-time table (not a velocity model: refused)",
        reads=_KIND,
        writes=(),
        read=_read_crt,
        extensions=(".crt",),
    ),
    Format(
        name="growclust.vzmodel",
        description="GrowClust velocity model (depth vp vs points; gradients need "
        "gradient_step)",
        reads=_KIND,
        writes=(),
        read=_read_vzmodel,
        read_options=("vp_vs_ratio", "gradient_step"),
    ),
    Format(
        name="nonlinloc.layer",
        description="NonLinLoc LAYER statements (a control file or a file of "
        "them; gradients need gradient_step)",
        reads=_KIND,
        writes=(),
        read=_read_layer,
        read_options=("gradient_step",),
    ),
    Format(
        name="nonlinloc.model",
        description="NonLinLoc model grids <root>.P.mod and <root>.S.mod (3D)",
        reads=_KIND,
        writes=(),
        read=_read_model,
    ),
    Format(
        name="hypodd.inp",
        description="the model of hypoDD.inp",
        reads=_KIND,
        writes=(),
        read=_read_hypodd_inp,
    ),
    Format(
        name="taup.nd",
        description="TauP .nd model (gradients need gradient_step; no fluid layers)",
        reads=_KIND,
        writes=(),
        read=_taup_reader(_taup.parse_nd),
        extensions=(".nd",),
        read_options=("gradient_step",),
    ),
    Format(
        name="taup.tvel",
        description="TauP .tvel model (gradients need gradient_step; no fluid layers)",
        reads=_KIND,
        writes=(),
        read=_taup_reader(_taup.parse_tvel),
        extensions=(".tvel",),
        read_options=("gradient_step",),
    ),
)
