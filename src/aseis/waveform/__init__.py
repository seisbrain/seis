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

`stretching()`, `mwcs()`, `wcc()` and `dtw()` measure the relative
velocity change (dv/v) of current waveforms against a reference (coda
wave interferometry on repeating-event codas or noise correlation
functions), in Rust; each has an ``*_arrays`` form for numpy arrays.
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
from aseis.waveform._dvv import (
    DVV_DEFAULTS,
    DVV_LIMITS,
    DVV_STATUS,
    dtw,
    dtw_arrays,
    mwcs,
    mwcs_arrays,
    stretching,
    stretching_arrays,
    wcc,
    wcc_arrays,
)
from aseis.waveform._warnings import (
    DvvWarning,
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
    "DVV_DEFAULTS",
    "DVV_LIMITS",
    "DVV_STATUS",
    "DvvWarning",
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
    "dtw",
    "dtw_arrays",
    "from_obspy",
    "mwcs",
    "mwcs_arrays",
    "read",
    "stretching",
    "stretching_arrays",
    "to_obspy",
    "wcc",
    "wcc_arrays",
]
