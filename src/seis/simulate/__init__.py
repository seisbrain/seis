"""
Simulations of waves that step the motion of the ground forward in time, where
`seis.greens` sums plane waves in layers.

- `seis.simulate.specfem2d` (``sf2``): waves in a vertical section, by
  spectral elements (SPECFEM2D).
"""

from seis import _lazy

__getattr__, __dir__ = _lazy.attributes(__name__, globals(), modules=("specfem2d",))
