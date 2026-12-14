"""
NonLinLoc (Lomax) probabilistic, non-linear earthquake location.
See :func:`locate`.
"""

from aseis.reference.nonlinloc.core import locate, read_hypocenters

__all__ = ["locate", "read_hypocenters"]
