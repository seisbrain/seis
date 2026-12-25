"""
The velocity model files of the programs, read by each program's own parser as one of
the classes of `seis.core.earth`: the format says which.

``hypoinverse.crh`` and ``hypodd.inp`` are layers; ``growclust.vzmodel``,
``hash.velocity``, ``nonlinloc.layer``, ``taup.nd`` and ``taup.tvel`` are points with
gradients between them; ``nonlinloc.model`` is a grid. ``growclust.vzmodel`` and
``hypodd.inp`` are read only where ``file_format`` names them.

The text formats are recognized by their own parsers on the first 64 KiB
of the content (cut at a line end), never on content with a NUL byte.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from seis._patch import Patch
from seis._seis import common as _common
from seis._seis import growclust as _growclust
from seis._seis import hypoinverse as _hyp
from seis._seis import nonlinloc as _nll
from seis._seis import taup as _taup
from seis.core import grid as _grid
from seis.core.earth import (
    BOUNDARIES,
    MATERIAL,
    GradientModel,
    GridModel,
    LayeredModel,
)
from seis.io._format import Format
from seis.io._grid import _header_path
from seis.io._source import PREFIX, Source, open_source, write_text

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
    with src.named("not a CRH file: "):
        _, model = _hyp.read_crh(src.text())
    params = model.parameters()
    return params["velocity"], params["top"]


def _at(tops: np.ndarray, values: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """The value of the layer each depth is in (tops start at 0)."""
    return values[np.searchsorted(tops, depth, side="right") - 1]


def _read_crh(src: Source, kind: str, s_source=None) -> LayeredModel:
    (vp, top), vs = _crh_layers(src), None
    if s_source is not None:
        vs, s_top = _crh_layers(open_source(s_source))
        # every top of either file (both start at 0): no velocity is changed
        tops = np.union1d(top, s_top)
        vp, vs, top = _at(top, vp, tops), _at(s_top, vs, tops), tops
    with src.named():
        return LayeredModel(depth_min=top, vp=vp, vs=vs)


def _read_crt(src: Source, kind: str) -> LayeredModel:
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


def _read_vzmodel(src: Source, kind: str) -> GradientModel:
    """The ``depth vp vs`` points (km, km/s) of a GrowClust model. A Vs of 0 is none."""
    d = _growclust.parse_velocity_model(src.text(), src.name)
    none = d["vs"] == 0.0
    if none.any() and not none.all():
        raise ValueError(
            f"{src.name}: its S velocities are 0, which is none, at some depths: give "
            "all of them, or none and vp_vs_ratio"
        )
    with src.named():
        vs = None if none.all() else d["vs"]
        return GradientModel(depth=d["depth"], vp=d["vp"], vs=vs)


def is_table_of_numbers(src: Source) -> bool:
    """Whether the content is lines of three numbers or more alone, which do not
    say if the velocities are layers' or points' of a profile (GrowClust's)."""
    text, _ = _head(src) or ("", False)
    rows = [line.replace(",", " ").split() for line in text.splitlines()]
    try:
        return any(rows) and all(len(list(map(float, r))) > 2 for r in rows if r)
    except ValueError:
        return False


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


def _read_layer(src: Source, kind: str) -> GradientModel:
    with src.named("no NonLinLoc LAYER model: "):
        layers = _layers(src.text())
    depth, vp, vp_grad, vs, vs_grad = layers[:, :5].T
    if np.any(np.diff(depth) <= 0):  # (in a profile, equal depths are an interface)
        raise ValueError(f"{src.name}: the tops of its LAYERs must strictly increase")
    if vp_grad[-1] or vs_grad[-1]:
        raise ValueError(
            f"{src.name}: its last LAYER (the half-space) has a velocity gradient, "
            "which has no bottom to be a point"
        )
    # the points: each layer's top and its bottom (the next top)
    thick = np.diff(depth)
    z = np.repeat(depth, 2)[1:]
    p = np.append(np.column_stack([vp[:-1], vp[:-1] + vp_grad[:-1] * thick]), vp[-1])
    s = np.append(np.column_stack([vs[:-1], vs[:-1] + vs_grad[:-1] * thick]), vs[-1])
    with src.named():
        return GradientModel(depth=z, vp=p, vs=s)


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


def _read_model(src: Source, kind: str) -> GridModel:
    path = src.require_path("a NonLinLoc model grid")
    roots = model_roots(path)
    if "P" not in roots:
        raise ValueError(f"{src.name}: no NonLinLoc P model grid (<root>.P.mod.hdr)")
    grids = {f"v{wave.lower()}": _model_grid(root) for wave, root in roots.items()}
    with src.named():
        return grid_model({n: grid.update(v) for n, (v, grid) in grids.items()})


def grid_model(patches: dict[str, Patch]) -> GridModel:
    """The model of patches on one grid, by the names of their numbers."""
    dims = _grid.DIMS_3D
    numbers = "vp" in patches and patches.keys() <= MATERIAL.keys()
    if not numbers or any(patch.dims != dims for patch in patches.values()):
        has = (
            f"{name} on {', '.join(p.dims) or 'none'}" for name, p in patches.items()
        )
        raise ValueError(
            "not a velocity model, which has vp, and may have vs, density, qp and qs, "
            f"on x, y, depth: it has {'; '.join(has)}"
        )
    frames = [
        (patch.attrs.get("projection"), *map(patch.get_coord, dims))
        for patch in patches.values()
    ]
    if any(frame != frames[0] for frame in frames):
        raise ValueError("its grids differ in their nodes or projection")
    axes = dict(zip(("projection", *dims), frames[0], strict=True))
    return GridModel(**axes, **{name: patch.data for name, patch in patches.items()})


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


def _read_hypodd_inp(src: Source, kind: str) -> LayeredModel:
    from seis.locate.hypodd.io import _velocity_model_of, read_hypodd_inp

    with src.named("not a hypoDD.inp file: "):
        inp = read_hypodd_inp(text=src.text())
    layers = _velocity_model_of(inp["velocity_model"], src.name)
    with src.named():
        return LayeredModel(**layers.rename(columns={"depth": "depth_min"}))


# -------------------------------------------------------------------- TauP


def _taup_reader(parse):
    """The reader of a TauP model format, with ``parse`` its points."""

    def read(src: Source, kind: str) -> GradientModel:
        with src.named("not a TauP model: "):
            points = parse(src.text())
        # (nan at all points says that there are no densities)
        has = [n for n in MATERIAL if n in points and not np.isnan(points[n]).all()]
        numbers = {n: points[n] for n in has}
        for q in {"qp", "qs"} & numbers.keys():
            # (0 is no attenuation, as of S in the outer core)
            numbers[q] = np.where(numbers[q] == 0.0, np.inf, numbers[q])
        named = {n: points[n] for n in BOUNDARIES if points[n] is not None}
        names = np.full(len(points["depth"]), "", dtype=object)
        for name, depth in named.items():
            first = np.argmax(points["depth"] == depth)
            names[first] = f"{names[first]} {name}".strip()
        with src.named():
            return GradientModel(
                depth=points["depth"],
                **numbers,
                discontinuity=names if named else None,
            )

    return read


def _write_nd(model: GradientModel, dest, kind: str) -> None:
    """TauP's ``.nd`` file of a model: km, km/s and g/cm³."""
    table, has = model.to_frame(), model._numbers
    if has not in ([*MATERIAL][:n] for n in (2, 3, 5)) or table["depth"].iloc[0] != 0:
        raise ValueError(
            "a TauP .nd file begins at depth 0 and holds vp and vs, then density, then "
            f"qp and qs; this model begins at {table['depth'].iloc[0]:g} m and has "
            f"{', '.join(has)}"
        )
    names, lines = model._boundaries(), []
    for row in table[["depth", *has]].itertuples(index=False):
        km = [x / 1000 for x in row[:4]]
        q = [0.0 if x == np.inf else x for x in row[4:]]
        lines.append(" ".join(map(repr, km + q)))
        lines += [name for name, depth in names.items() if depth == row.depth]
        names = {name: depth for name, depth in names.items() if depth != row.depth}
    write_text(dest, "\n".join(lines) + "\n")


FORMATS = (
    Format(
        name="hypoinverse.crh",
        description="Hypoinverse CRH layers (of one wave; s_source has those of S)",
        reads=_KIND,
        writes=(),
        read=_read_crh,
        sniff=lambda src, kind: _parses(src, _hyp.read_crh),
        extensions=(".crh",),
        read_options=("s_source",),
    ),
    Format(
        name="hypoinverse.crt",
        description="Hypoinverse CRT travel-time table (not a velocity model: refused)",
        reads=_KIND,
        writes=(),
        read=_read_crt,
        sniff=_sniff_crt,
        extensions=(".crt",),
    ),
    Format(
        name="growclust.vzmodel",
        description="GrowClust velocity model (points of depth, vp and vs; only with "
        "file_format)",
        reads=_KIND,
        writes=(),
        read=_read_vzmodel,
    ),
    Format(
        name="nonlinloc.layer",
        description="NonLinLoc LAYER statements (a control file or a file of them)",
        reads=_KIND,
        writes=(),
        read=_read_layer,
        sniff=_sniff_layer,
    ),
    Format(
        name="nonlinloc.model",
        description="NonLinLoc model grids <root>.P.mod and <root>.S.mod",
        reads=_KIND,
        writes=(),
        read=_read_model,
        sniff=_sniff_model,
        aliases=("nlloc_model",),
    ),
    Format(
        name="hypodd.inp",
        description="the model of hypoDD.inp (only with file_format)",
        reads=_KIND,
        writes=(),
        read=_read_hypodd_inp,
    ),
    Format(
        name="taup.nd",
        description="TauP .nd model (points, with the boundaries that they name)",
        reads=_KIND,
        writes=_KIND,
        read=_taup_reader(_taup.parse_nd),
        write=_write_nd,
        extensions=(".nd",),
    ),
    Format(
        name="taup.tvel",
        description="TauP .tvel model (points)",
        reads=_KIND,
        writes=(),
        read=_taup_reader(_taup.parse_tvel),
        extensions=(".tvel",),
    ),
)
