"""
HASH (Hardebeck & Shearer) focal mechanisms from P-wave polarities and,
optionally, S/P amplitude ratios. See :func:`focal_mechanisms`.
"""

from aseis.reference.hash.core import focal_mechanisms, read_output

__all__ = ["focal_mechanisms", "read_output"]
