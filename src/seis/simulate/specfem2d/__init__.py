"""
Waves in a vertical section through the ground, by spectral elements
(SPECFEM2D): model, mesh and solver.

- `section()` is the model: the layers of a velocity model between two ends,
  with topography, uneven interfaces and bodies (`body()`: basins, cavities).
- `mesh()` cuts it into elements fine enough for a highest frequency.
- `simulate()` runs sources (`source()`) in a mesh and returns the motion at
  receivers, the strain along a `cable()` or pictures on a `grid()`, as a
  `seis.Patch`.
- `requirements()` tells beforehand what a run takes.

Nothing changes across the section: a source is an endless line, not a
point. Arrival times and kinds of waves are right; amplitudes and the shape
of pulses differ from those of an earthquake or a shot.
"""

from seis.simulate.specfem2d._mesh import Body, Mesh, Section, body, mesh, section
from seis.simulate.specfem2d.core import (
    DEFAULTS,
    LIMITS,
    Cable,
    Grid,
    Source,
    cable,
    grid,
    requirements,
    simulate,
    source,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("komatitsch1998", "komatitsch1999", "komatitsch2000", "stacey1988")

__all__ = [
    "DEFAULTS",
    "LIMITS",
    "Body",
    "Cable",
    "Grid",
    "Mesh",
    "Section",
    "Source",
    "body",
    "cable",
    "grid",
    "mesh",
    "requirements",
    "section",
    "simulate",
    "source",
]
