"""
Functions of many waveforms, in Rust: cross-correlation, clustering,
rotation, noise correlations and local slopes. `seis.Patch` and `seis.Spool` have the
processing of each one, such as filters and the instrument response.

`correlation_differential_times()` measures the differential times of a
catalog's pick pairs by waveform cross-correlation (HypoDD's dt.cc,
GrowClust's xcordata).

`cluster()` clusters waveforms by similarity and finds the shifts that line
them up; `trim_to()` cuts windows around the picks, or around where the
traces of a cluster line up.

`rotate()` turns the components of each station: north and east into
radial and transverse, and back, or those of any orientation into up, north
and east.

`reject_windows()` leaves earthquakes and glitches out of the windows of
ambient noise, and `stack()` averages the correlations of the windows, all or
by period. The steps between them are methods of `seis.Patch` and `seis.Spool`.

`local_slopes()` finds the slope of the arrivals at each sample of a dense
array, such as a DAS recording, and how sure it is.
"""

from seis.waveform._noise import reject_windows, stack
from seis.waveform._rotate import rotate
from seis.waveform._slopes import SLOPE_LIMITS, local_slopes
from seis.waveform._window import Clusters, cluster, trim_to
from seis.waveform._xcorr import SETTINGS, correlation_differential_times

__all__ = [
    "SETTINGS",
    "SLOPE_LIMITS",
    "Clusters",
    "cluster",
    "correlation_differential_times",
    "local_slopes",
    "reject_windows",
    "rotate",
    "stack",
    "trim_to",
]
