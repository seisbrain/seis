"""
The velocity model files of the programs, read as velocity models
(`seis.io.read_velocity_model()`) by each program's own parser.

- ``hypoinverse.crh``: a Hypoinverse CRH file holds one wave's layers, so
  the 1D model needs ``vp_vs_ratio=`` (S = P / ``vp_vs_ratio``) or ``s_source=`` (a CRH
  file of the S layers; the model's layers are split at the tops of both).
- ``hypoinverse.crt``: a travel-time table, not a velocity model: refused.
- ``growclust.vzmodel``: GrowClust's ``depth vp vs`` points, read by
  ``seis.locate.growclust.io`` (gradients cut into layers of
  ``gradient_step`` m, depths from ``datum``).
- ``nonlinloc.layer``: the ``LAYER`` statements of a NonLinLoc control
  file (or of a file of them); velocity gradients need ``gradient_step=``
  (they are cut into layers of at most that many m) and are refused
  without it. Densities are not part of a velocity model and are dropped.
- ``nonlinloc.model``: NonLinLoc model grids ``<root>.P.mod`` and (when
  present) ``<root>.S.mod`` (``.hdr`` and ``.buf``), as a 3D model in
  m/s on nodes in m; the source names either grid's file or root, or
  ``<root>``.
- ``hypodd.inp``: the model section of hypoDD.inp, its first layer top
  moved to 0 as `seis.locate.hypodd.io.read_inputs()` moves it; only with
  ``format="hypodd.inp"``.
- ``taup.nd``, ``taup.tvel``: TauP's model files (`seis.taup.io`), points
  of a profile whose velocities are linear between them: gradients need
  ``gradient_step=`` (cut as ``nonlinloc.layer``'s), and fluid layers (S
  velocity 0, an ocean or a core) are refused. `seis.taup` reads them
  exactly, as TauP profiles.

The text formats are recognized by their own parsers on the first 64 KiB
of the content (cut at a line end), never on content with a NUL byte.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from seis._seis import common as _common
from seis._seis import growclust as _growclust
from seis._seis import hypodd as _hypodd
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
from seis.io._source import PREFIX, Source, open_source
from seis.io.grid import _header_path

#: Formats that hold 3D models only (a 1D-only program refuses them unread).
THREE_D_ONLY = ("nonlinloc.model",)

_KIND = ("velocity_model",)


def _head(src: Source) -> tuple[str, bool] | None:
    """The start of the content as text, cut at the last line end when the
    prefix may not be all of it, and whether it was cut; None for content
    with a NUL byte (binary), or a prefix without a line end."""
    head = src.prefix()
    if b"\x00" in head:
        return None
    truncated = len(head) >= PREFIX
    if truncated:
        end = head.rfind(b"\n")
        if end < 0:
            return None
        head = head[: end + 1]
    return _common.decode_text(head), truncated


def _parses(src: Source, parse) -> bool:
    head = _head(src)
    if head is None:
        return False
    try:
        parse(head[0])
    except ValueError:
        return False
    return True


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
        given = (
            "not both" if vp_vs_ratio is not None else "to seis.io.read_velocity_model"
        )
        raise ValueError(
            f"{src.name}: a Hypoinverse CRH file holds the layers of one wave; "
            "give vp_vs_ratio= (S = P / vp_vs_ratio) or s_source= (the CRH file of "
            f"the S layers), {given}"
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


def _sniff_crt(src: Source, kind: str | None) -> bool:
    head = _head(src)
    if head is None:
        return False
    text, truncated = head
    try:
        _hyp.read_crt(text)
    except ValueError as e:
        # (a table longer than the prefix ends early there)
        return truncated and "ends early" in str(e)
    return True


# --------------------------------------------------------------- GrowClust


def _read_vzmodel(
    src: Source,
    kind: str,
    datum: float = 0.0,
    vp_vs_ratio: float = 1.732,
    gradient_step: float = 250.0,
) -> pd.DataFrame:
    from seis.locate.growclust.io import _velocity_model_of

    return _velocity_model_of(src.text(), src.name, datum, vp_vs_ratio, gradient_step)


def _vzmodel_points(text: str) -> None:
    """Detection only: lines of numbers alone (GrowClust reads the first three
    of each line, so text such as a NonLinLoc grid header would read too),
    at least three on every line, which tells a vzmodel from a HASH ``vz``
    file (``hash.velocity``: depth and P velocity, two numbers a line)."""
    for line in text.splitlines():
        tokens = line.split()
        if tokens and len(tokens) < 3:
            raise ValueError("fewer than three numbers")
        for token in tokens:
            float(token)
    if not len(_growclust.parse_velocity_model(text, "")["depth"]):
        raise ValueError("no points")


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
            "those (format='nonlinloc.model')"
        )
    lines = [line for key, line in statements if key == "LAYER"]
    if not lines:
        raise ValueError("no LAYER statements")
    return _nll.control_inputs("\n".join(lines))["layers"]


def _sniff_layer(src: Source, kind: str | None) -> bool:
    """LAYER statements in the prefix; or, when the prefix holds only
    comments and statements (a control file) and ends before any LAYER, in
    the whole text."""
    head = _head(src)
    if head is None:
        return False
    text, truncated = head
    if truncated and not any(key == "LAYER" for key, _ in _statements(text)):
        control = all(
            key.startswith("#") or key.isupper() for key, _ in _statements(text)
        )
        if not control:
            return False
        text = src.text()
    try:
        _layers(text)
    except ValueError:
        return False
    return True


def _read_layer(src: Source, kind: str, gradient_step=None) -> pd.DataFrame:
    try:
        layers = _layers(src.text())
    except ValueError as e:
        raise ValueError(f"{src.name}: no NonLinLoc LAYER model: {e}") from e
    depth, vp, vp_grad, vs, vs_grad = layers[:, :5].T
    graded = (vp_grad != 0) | (vs_grad != 0)
    try:
        if not graded.any():
            return layered_model(depth, vp, vs)
        if gradient_step is None:
            raise ValueError(
                "its LAYER statements have velocity gradients, which constant "
                "layers cannot hold: give gradient_step= (m) to cut them into "
                "layers that thin"
            )
        if graded[-1]:
            raise ValueError(
                "its last LAYER (the half-space) has a velocity gradient, which "
                "has no bottom to cut into layers"
            )
        # the profile of points: each layer's top and its bottom (the next
        # top) on its gradient
        thick = np.diff(depth)
        z = np.repeat(depth, 2)[1:]
        p = np.column_stack([vp[:-1], vp[:-1] + vp_grad[:-1] * thick]).ravel()
        s = np.column_stack([vs[:-1], vs[:-1] + vs_grad[:-1] * thick]).ravel()
        return layered_model_from_profile(
            z, np.append(p, vp[-1]), np.append(s, vs[-1]), gradient_step=gradient_step
        )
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


def _model_grid(root: Path) -> tuple[np.ndarray, xr.DataArray]:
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
    # (a model grid type is a 3D DataArray: no 2D grid, no angles)
    assert isinstance(grid, xr.DataArray) and grid.dims == _grid.DIMS_3D
    spacing = grid.attrs["spacing"]
    if grid_type == "SLOW_LEN" and len(set(spacing)) != 1:
        raise ValueError(f"{root}: a SLOW_LEN grid needs equal spacings, not {spacing}")
    values = grid.values
    if grid_type != "VELOCITY_METERS":
        # one float64 copy (the file's values are float32 or kept with the
        # grid), converted in place
        values = convert(values.astype(np.float64), spacing[0])
    return values, grid


def _read_model(src: Source, kind: str) -> xr.Dataset:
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
            x=grid["x"].values,
            y=grid["y"].values,
            depth=grid["depth"].values,
            projection=grid.attrs.get("projection"),
            spacing=grid.attrs["spacing"],
        )
    except ValueError as e:
        raise ValueError(f"{src.name}: {e}") from e


def _sniff_model(src: Source, kind: str | None) -> bool:
    """Model grids named by ``src``; for any kind (None), not a grid's own
    file or root, which is ``nonlinloc.grid``."""
    if src.path is None or not src.path.name:  # (".", "/": no model root)
        return False
    if kind is None and _header_path(src.path).exists():
        return False
    roots = model_roots(src.path)
    if "P" not in roots:
        return False
    try:
        header = _common.parse_grid_header(_common.read_text(_header_path(roots["P"])))
    except (OSError, ValueError):
        return False
    return header["grid_type"] in _MODEL_TYPES


# ------------------------------------------------------------------ HypoDD


def _read_hypodd_inp(src: Source, kind: str) -> pd.DataFrame:
    from seis.locate.hypodd.io import _velocity_model_of

    try:
        inp = _hypodd.parse_hypodd_inp(src.text())
    except ValueError as e:
        raise ValueError(f"{src.name}: not a hypoDD.inp file: {e}") from e
    return _velocity_model_of(inp, src.name)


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
        span = np.diff(depth) > 0
        graded = span & ((np.diff(vp) != 0) | (np.diff(vs) != 0))
        if graded.any() and gradient_step is None:
            raise ValueError(
                f"{src.name}: velocity gradients, which constant layers cannot "
                "hold: give gradient_step= (m) to cut them into layers that thin"
            )
        step = np.inf if gradient_step is None else float(gradient_step)
        from seis.taup.io import _name

        return layered_model_from_profile(
            depth, vp, vs, gradient_step=step, name=_name(src)
        )

    return read


FORMATS = (
    Format(
        name="hypoinverse.crh",
        module="seis.locate.hypoinverse.io",
        description="Hypoinverse CRH layered model (one wave: needs vp_vs_ratio= or "
        "s_source=)",
        reads=_KIND,
        writes=(),
        read=_read_crh,
        sniff=lambda src, kind: _parses(src, _hyp.read_crh),
        extensions=(".crh",),
        read_options=("vp_vs_ratio", "s_source"),
    ),
    Format(
        name="hypoinverse.crt",
        module="seis.locate.hypoinverse.io",
        description="Hypoinverse CRT travel-time table (not a velocity model: refused)",
        reads=_KIND,
        writes=(),
        read=_read_crt,
        sniff=_sniff_crt,
        extensions=(".crt",),
    ),
    Format(
        name="growclust.vzmodel",
        module="seis.locate.growclust.io",
        description="GrowClust velocity model (depth vp vs points; gradients cut "
        "into layers)",
        reads=_KIND,
        writes=(),
        read=_read_vzmodel,
        sniff=lambda src, kind: _parses(src, _vzmodel_points),
        read_options=("datum", "vp_vs_ratio", "gradient_step"),
    ),
    Format(
        name="nonlinloc.layer",
        module="seis.locate.nonlinloc.io",
        description="NonLinLoc LAYER statements (a control file or a file of "
        "them; gradients need gradient_step=)",
        reads=_KIND,
        writes=(),
        read=_read_layer,
        sniff=_sniff_layer,
        read_options=("gradient_step",),
    ),
    Format(
        name="nonlinloc.model",
        module="seis.io.grid",
        description="NonLinLoc model grids <root>.P.mod and <root>.S.mod (3D)",
        reads=_KIND,
        writes=(),
        read=_read_model,
        sniff=_sniff_model,
        aliases=("nlloc_model",),
    ),
    Format(
        name="hypodd.inp",
        module="seis.locate.hypodd.io",
        description="the model of hypoDD.inp (only with format=)",
        reads=_KIND,
        writes=(),
        read=_read_hypodd_inp,
    ),
    Format(
        name="taup.nd",
        module="seis.taup.io",
        description="TauP .nd model (gradients need gradient_step=; no fluid layers)",
        reads=_KIND,
        writes=(),
        read=_taup_reader(_taup.parse_nd),
        extensions=(".nd",),
        read_options=("gradient_step",),
    ),
    Format(
        name="taup.tvel",
        module="seis.taup.io",
        description="TauP .tvel model (gradients need gradient_step=; no fluid layers)",
        reads=_KIND,
        writes=(),
        read=_taup_reader(_taup.parse_tvel),
        extensions=(".tvel",),
        read_options=("gradient_step",),
    ),
)
