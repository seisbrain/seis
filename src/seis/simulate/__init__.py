"""
Simulations of waves in models too uneven for the layered models of
`seis.greens`.

- `seis.simulate.specfem2d` (``sf2``): waves in a vertical section, by
  spectral elements (SPECFEM2D).
"""

from seis import _lazy

__getattr__, __dir__ = _lazy.attributes(__name__, globals(), modules=("specfem2d",))
