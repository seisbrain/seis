"""
SPECFEM2D 8.1.0, run as the original programs on a mesh of
`seis.synthetic.specfem2d`. See `seismograms()`.
"""

from seis.test.reference.specfem2d.core import seismograms, write_mesh

__all__ = ["seismograms", "write_mesh"]
