"""
Waveform processing in Rust behind ObsPy's ``Trace`` and ``Stream``.

`Trace` and `Stream` subclass ObsPy's classes and run
``detrend``, ``taper``, Butterworth ``filter``, ``differentiate``,
``integrate``, ``normalize``, ``trim``/``slice``, ``Stream.merge``,
``remove_response`` and ``remove_sensitivity`` in Rust, a stream's traces
in parallel. Unlike ObsPy, these methods return a new object and leave
their input unchanged unless called with ``inplace=True``. Everything
else (reading, writing, plotting, ...) is ObsPy's.

`read()` wraps `obspy.read()`; `from_obspy()` and
`to_obspy()` convert without copying data.

`correlation_differential_times()` measures the differential times of a
catalog's pick pairs by waveform cross-correlation (HypoDD's dt.cc,
GrowClust's xcordata), in Rust; `correlation_differential_times_arrays()`
is its form for numpy arrays.

`align_picks()` and `align_similarity()` align a stream's traces on
their picks or by waveform similarity (`align_similarity_arrays()` for
arrays).
"""

from aseis.waveform._align import (
    ALIGNMENT_DEFAULTS,
    ALIGNMENT_LIMITS,
    ALIGNMENT_STATUS,
    align_picks,
    align_similarity,
    align_similarity_arrays,
)
from aseis.waveform._core import Stream, Trace, from_obspy, read, to_obspy
from aseis.waveform._warnings import (
    MissingWaveformWarning,
    UnalignedTraceWarning,
    WaveformWarning,
)
from aseis.waveform._xcorr import (
    CHANNELS,
    CORRELATION_LIMITS,
    CORRELATION_STATUS,
    DEFAULTS,
    correlation_differential_times,
    correlation_differential_times_arrays,
)

__all__ = [
    "ALIGNMENT_DEFAULTS",
    "ALIGNMENT_LIMITS",
    "ALIGNMENT_STATUS",
    "CHANNELS",
    "CORRELATION_LIMITS",
    "CORRELATION_STATUS",
    "DEFAULTS",
    "MissingWaveformWarning",
    "Stream",
    "Trace",
    "UnalignedTraceWarning",
    "WaveformWarning",
    "align_picks",
    "align_similarity",
    "align_similarity_arrays",
    "correlation_differential_times",
    "correlation_differential_times_arrays",
    "from_obspy",
    "read",
    "to_obspy",
]
