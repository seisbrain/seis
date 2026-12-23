"""
Relative velocity changes (dv/v) of the ground from the coda of noise
correlations or of repeating earthquakes.

`stretching()`, `mwcs()`, `wcc()` and `dtw()` compare current waveforms with a
reference, each by its own method, and give a table; `SETTINGS` has the names
and defaults of their rarely used ``settings``, and `STATUS` what the ``status``
in the table means.
"""

from seis.dvv.core import SETTINGS, STATUS, dtw, mwcs, stretching, wcc

__all__ = ["SETTINGS", "STATUS", "dtw", "mwcs", "stretching", "wcc"]
