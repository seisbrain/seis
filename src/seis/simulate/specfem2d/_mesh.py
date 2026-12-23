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


def frozen(value, dtype) -> np.ndarray:
    """A read-only copy."""
    out = np.array(value, dtype=dtype, order="C")
    out.flags.writeable = False
    return out


def is_sh(waves: str | None) -> bool:
    """Whether ``waves`` (None for the default) are SH waves."""
    from seis.simulate.specfem2d.core import DEFAULTS  # (core imports this module)

    waves = DEFAULTS.value("waves", waves)
    if waves not in ("P-SV", "SH"):
        raise ValueError(f"waves: must be 'P-SV' or 'SH', got {waves!r}")
    return waves == "SH"


@dataclasses.dataclass(frozen=True, eq=False)
class Section:
    """
    The model of a vertical section, made by `section()`.

    Parameters
    ----------
    layers : pandas.DataFrame
        The layers from the top down: ``depth`` of the top (m), ``vp`` and
        ``vs`` (m/s) and ``density`` (kg/m³).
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
    Elements that fill a section, made by `mesh()`.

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
        ``vp`` and ``vs`` (m/s) and ``density`` (kg/m³).
    max_frequency : float
        The highest frequency (Hz) it is meant for. At it the longest side of
        an element must be no longer than one wavelength of the S waves there.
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
        put(self, "materials", pd.DataFrame(columns))
        put(self, "max_frequency", positive("max_frequency", self.max_frequency))
        resolved = self.check()["resolved_frequency"]
        if self.max_frequency > resolved * (1 + 1e-9):
            raise ValueError(
                "max_frequency: the elements are too large, must be at most "
                f"{resolved:.6g} Hz, got {self.max_frequency:.6g}"
            )

    def _arrays(self) -> tuple[np.ndarray, ...]:
        """The mesh as the binding takes it: z up, from the bottom row."""
        up = (self.x, -self.depth, self.material)
        columns = (self.materials[c].to_numpy() for c in COLUMNS[1:])
        return *(np.ascontiguousarray(a[::-1]) for a in up), *columns

    def check(self, *, waves: str | None = None) -> dict:
        """
        Measure the mesh.

        Parameters
        ----------
        waves : str, default "P-SV"
            Count the memory for these waves, ``"P-SV"`` or ``"SH"``.

        Returns
        -------
        dict
            ``elements``; ``points``; ``crossing_time``, the shortest time
            (s) a P wave takes between two points of an element, across it
            if it is slanted;
            ``resolved_frequency`` (Hz), at which the longest side of some
            element is one S wavelength; ``memory`` (bytes) of the solver.
        """
        return _specfem2d.check_mesh(*self._arrays(), sh=is_sh(waves))


def section(velocity_model, *, x, bottom: float) -> Section:
    """
    The model of a vertical section: flat layers between two ends.

    Parameters
    ----------
    velocity_model : pandas.DataFrame or path-like
        The layers, as `seis.core.velocity.layered_model()` makes them, with
        ``density``; or a file of them. The first layer's ``depth`` is the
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
        If the model is not a layered one with densities or has quality
        factors, or the ends or the bottom enclose nothing.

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
    given = [c for c in ("qp", "qs") if c in getattr(model, "columns", ())]
    layers = _layer_table(model, (*COLUMNS, *given), program="SPECFEM2D")
    layers = check_layered_model(layers)
    for name in given:
        if np.isfinite(layers[name]).any():
            raise ValueError(
                f"velocity_model: {name} is not used, as waves are not attenuated "
                "here; leave qp and qs out"
            )
    layers = layers[list(COLUMNS)]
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
    section: Section,
    *,
    max_frequency: float,
    elements_per_wavelength: float | None = None,
) -> Mesh:
    """
    Cut a section into elements.

    The rows of elements follow the layers. In each layer they are at most
    the shortest S wavelength at ``max_frequency`` over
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
    TypeError
        If ``section`` is not a `Section`.
    ValueError
        If ``elements_per_wavelength`` is below 1, or the mesh would have more
        elements than ``LIMITS["max_elements"]``.
    """
    from seis.simulate.specfem2d.core import DEFAULTS  # (core imports this module)

    if not isinstance(section, Section):
        raise TypeError(
            f"section: must be a Section, from section(), got {type(section).__name__}"
        )
    fmax = positive("max_frequency", max_frequency)
    name = "elements_per_wavelength"
    per = positive(name, DEFAULTS.value(name, elements_per_wavelength))
    if per < 1:
        raise ValueError(f"elements_per_wavelength: must be at least 1, got {per}")
    layers = section.layers
    size = layers["vs"].to_numpy() / (fmax * per)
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
