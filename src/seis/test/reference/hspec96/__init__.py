"""
hprep96, hspec96 and hpulse96 (Computer Programs in Seismology, R. B.
Herrmann): the step-response basis traces of a layered model, converted
to seis's convention. See `compute_arrays()`.
"""

from seis.test.reference.hspec96.core import compute_arrays, read_file96

__all__ = ["compute_arrays", "read_file96"]
