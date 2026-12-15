"""
NonLinLoc (Lomax) probabilistic, non-linear earthquake location.
See `locate()`.
"""

from aseis.reference.nonlinloc.core import locate, read_hypocenters

__all__ = ["locate", "read_hypocenters"]
