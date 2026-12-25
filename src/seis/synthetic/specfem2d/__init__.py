"""
Waves in a vertical section through the ground, by spectral elements
(SPECFEM2D): mesh and solver.

- `mesh()` cuts an earth model, a `seis.LayeredModel` or a `seis.SectionModel`,
  into elements fine enough for a highest frequency.
- `simulate()` runs sources (`source()`) in a mesh and returns the motion at
  receivers, the strain along a `cable()` or pictures on a `grid()`, as a
  `seis.Patch`.
- `requirements()` tells beforehand what a run takes.

Nothing changes across the section: a source is an endless line, not a
point. Arrival times and kinds of waves are right; amplitudes and the shape
of pulses differ from those of an earthquake or a shot.
"""

from seis.synthetic.specfem2d._mesh import Mesh, mesh
from seis.synthetic.specfem2d.core import (
    SETTINGS,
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
    "SETTINGS",
    "Cable",
    "Grid",
    "Mesh",
    "Source",
    "cable",
    "grid",
    "mesh",
    "requirements",
    "simulate",
    "source",
]
