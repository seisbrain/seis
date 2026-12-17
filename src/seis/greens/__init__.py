"""
Green's functions: basis traces of layered media for synthetic
seismograms.

One engine per method, imported by name: `seis.greens.qseis` (the
reflectivity method of QSEIS).

The conventions: SI units (m, s, N·m, N), displacement for a step
source, Z up, R away from the source, T 90° clockwise from R seen from
above (ObsPy's ``NE->RT``), depths positive down from the model's top.
"""

from seis import _lazy

__getattr__, __dir__ = _lazy.attributes(__name__, globals(), modules=("qseis",))
