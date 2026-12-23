"""The model of a section and its mesh."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

from seis._seis import specfem2d as _specfem2d
from seis.core._checks import positive
from seis.core.velocity import _layer_table, _read_1d, check_layered_model

#: The columns of a velocity model a section needs.
COLUMNS = ("depth", "vp", "vs", "density")

#: Those it may have: quality factors, infinite for no attenuation.
QUALITY = ("qp", "qs")


def frozen(value, dtype) -> np.ndarray:
    """A read-only copy."""
    out = np.array(value, dtype=dtype, order="C")
    out.flags.writeable = False
    return out


@dataclasses.dataclass(frozen=True, eq=False)
class Section:
    """
    The model of a vertical section, made by `section()`.

    Parameters
    ----------
    layers : pandas.DataFrame
        The layers from the top down: ``depth`` of the top (m), ``vp`` and
        ``vs`` (m/s, 0 for a fluid), ``density`` (kg/m³), ``qp`` and ``qs``.
    x : tuple of float
        The two ends of the section (m).
    bottom : float
        Depth of its bottom (m below sea level).
    """

    layers: pd.DataFrame
    x: tuple[float, float]
    bottom: float


@dataclasses.dataclass(frozen=True, eq=False)
class Mesh:
    """
    Elements that fill a section, made by `mesh()` or from arrays.

    The elements are quadrilaterals in ``nz`` rows and ``nx`` columns. The
    outer sides must be vertical and the bottom flat.

    Parameters
    ----------
    x, depth : numpy.ndarray
        Where the corners are (m, and m below sea level),
        ``(nz + 1, nx + 1)``, the top row first.
    material : numpy.ndarray
        The row of ``materials`` each element is made of, ``(nz, nx)``.
    materials : pandas.DataFrame
        ``vp`` and ``vs`` (m/s, 0 for a fluid) and ``density`` (kg/m³), and
        maybe the quality factors ``qp`` and ``qs``.
    max_frequency : float
        The highest frequency (Hz) it is meant for. At it the longest side of
        an element must be no longer than one wavelength of the S waves there
        (of the P waves in a fluid).
    """

    x: np.ndarray
    depth: np.ndarray
    material: np.ndarray
    materials: pd.DataFrame
    max_frequency: float

    def __post_init__(self):
        put = object.__setattr__
        for name in ("x", "depth"):
            put(self, name, frozen(getattr(self, name), np.float64))
        put(self, "material", frozen(self.material, np.int64))
        columns = {
            c: np.ascontiguousarray(self.materials[c], dtype=np.float64)
            for c in COLUMNS[1:]
        }
        none = np.full(len(self.materials), np.inf)
        for c in QUALITY:
            given = self.materials.get(c, none)
            columns[c] = np.ascontiguousarray(given, dtype=np.float64)
        put(self, "materials", pd.DataFrame(columns))
        put(self, "max_frequency", positive("max_frequency", self.max_frequency))
        if any(a.ndim != 2 for a in (self.x, self.depth, self.material)):
            raise ValueError("x, depth and material: must have two dimensions")
        resolved = self.check()["resolved_frequency"]
        if self.max_frequency > resolved * (1 + 1e-9):
            raise ValueError(
                "max_frequency: the elements are too large, must be at most "
                f"{resolved:.6g} Hz, got {self.max_frequency:.6g}"
            )

    def _arrays(self) -> tuple[np.ndarray, ...]:
        """The mesh as the binding takes it: z up, from the bottom row."""
        up = (self.x, -self.depth, self.material)
        columns = (self.materials[c].to_numpy() for c in (*COLUMNS[1:], *QUALITY))
        return *(np.ascontiguousarray(a[::-1]) for a in up), *columns

    def check(self, *, sh: bool = False) -> dict:
        """
        Measure the mesh.

        Parameters
        ----------
        sh : bool, default False
            Count the memory for SH waves instead of P-SV waves.

        Returns
        -------
        dict
            ``elements``; ``points``; ``crossing_time``, the shortest time
            (s) a P wave takes between two points of an element;
            ``resolved_frequency`` (Hz), at which the longest side of some
            element is one S wavelength (P in a fluid); ``memory`` (bytes) of
            the solver.
        """
        return _specfem2d.check_mesh(*self._arrays(), sh=sh)


def section(velocity_model, *, x, bottom: float) -> Section:
    """
    The model of a vertical section: flat layers between two ends.

    Parameters
    ----------
    velocity_model : pandas.DataFrame or path-like
        The layers, as `seis.core.velocity.layered_model()` makes them, with
        ``density``; or a file of them. With the quality factors ``qp`` and
        ``qs`` waves are damped (``inf`` for no attenuation). A layer of water
        has a ``vs`` of 0, in a table of your own (`layered_model()` takes
        none). The first layer's ``depth`` is the
        free surface, and the last layer goes down to ``bottom``.
    x : (float, float)
        The two ends of the section (m).
    bottom : float
        Depth of the bottom (m below sea level).

    Returns
    -------
    Section
        The model, for `mesh()`.

    Raises
    ------
    ValueError
        If the model is not a layered one with densities, or the ends or the
        bottom enclose nothing.

    Examples
    --------
    ```python
    import seis.simulate.specfem2d as sf2
    from seis.core import velocity

    model = velocity.layered_model(
        [0.0, 200.0], [1800.0, 3000.0], [900.0, 1700.0], density=[2000.0, 2300.0]
    )
    section = sf2.section(model, x=(0.0, 2000.0), bottom=1000.0)
    ```
    """
    model = _read_1d(velocity_model, "SPECFEM2D", "give a layered model")
    given = [c for c in QUALITY if c in getattr(model, "columns", ())]
    layers = _layer_table(model, (*COLUMNS, *given), program="SPECFEM2D")
    fluid = layers["vs"] == 0
    # (an S velocity that is allowed stands in for that of water in the check)
    held = layers["vs"].mask(fluid, layers["vp"] / 2)
    layers = check_layered_model(layers.assign(vs=held))
    layers["vs"] = layers["vs"].mask(fluid, 0.0)
    try:
        ends = [float(v) for v in x]
    except (TypeError, ValueError):
        ends = []
    if len(ends) != 2 or not np.all(np.isfinite(ends)) or not ends[0] < ends[1]:
        raise ValueError(f"x: must be two increasing numbers, got {x!r}")
    bottom = float(bottom)
    last = float(layers["depth"].iloc[-1])
    if not (math.isfinite(bottom) and bottom > last):
        raise ValueError(
            f"bottom: must be below the top of the last layer ({last} m), got {bottom}"
        )
    return Section(layers, (ends[0], ends[1]), bottom)


def mesh(
    section: Section, *, max_frequency: float, elements_per_wavelength: float = 1.5
) -> Mesh:
    """
    Cut a section into elements.

    The rows of elements follow the layers. In each layer they are at most
    the shortest S wavelength (in a fluid, P) at ``max_frequency`` over
    ``elements_per_wavelength`` high; all columns are as wide as the slowest
    layer needs.

    Parameters
    ----------
    section : Section
        The model.
    max_frequency : float
        The highest frequency (Hz) that must be right. A source may have no
        more than a few percent of its spectrum above it.
    elements_per_wavelength : float, default 1.5
        At least 1. An element has 5 points along each side, the outer ones
        shared.

    Returns
    -------
    Mesh
        The elements.

    Raises
    ------
    ValueError
        If ``elements_per_wavelength`` is below 1, or the mesh would have more
        elements than ``LIMITS["max_elements"]``.
    """
    fmax = positive("max_frequency", max_frequency)
    per = positive("elements_per_wavelength", elements_per_wavelength)
    if per < 1:
        raise ValueError(f"elements_per_wavelength: must be at least 1, got {per}")
    layers = section.layers
    slowest = layers["vs"].where(layers["vs"] > 0, layers["vp"])
    size = slowest.to_numpy() / (fmax * per)
    edges = np.append(layers["depth"].to_numpy(), section.bottom)
    # (a hair less, so that a layer of whole elements gets no more)
    cut = lambda length, h: np.maximum(np.ceil(length / h * (1 - 1e-9)), 1)  # noqa: E731
    width = section.x[1] - section.x[0]
    columns, rows = cut(width, size.min()), cut(np.diff(edges), size)
    limit = _specfem2d.LIMITS["max_elements"]
    if columns * rows.sum() > limit:
        raise ValueError(
            f"max_frequency: the mesh must have at most {limit} elements, "
            f"got {columns * rows.sum():.0f}; lower the frequency or the size"
        )
    rows = rows.astype(int)
    depth = np.concatenate(
        [
            np.linspace(a, b, n, endpoint=False)
            for a, b, n in zip(edges[:-1], edges[1:], rows, strict=True)
        ]
        + [edges[-1:]]
    )
    x, depth = np.meshgrid(np.linspace(*section.x, int(columns) + 1), depth)
    material = np.repeat(np.arange(len(layers)), rows)
    return Mesh(
        x=x,
        depth=depth,
        material=np.broadcast_to(material[:, None], (len(material), int(columns))),
        materials=layers,
        max_frequency=fmax,
    )
