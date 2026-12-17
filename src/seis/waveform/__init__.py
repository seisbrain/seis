"""
Waveform processing in Rust behind ObsPy's ``Trace`` and ``Stream``.

`Trace` and `Stream` subclass ObsPy's classes and run
``detrend``, ``taper``, Butterworth ``filter``, ``differentiate``,
``integrate``, ``normalize``, ``trim``/``slice``, ``Stream.merge``,
``remove_response`` and ``remove_sensitivity`` in Rust, a stream's traces
in parallel. Unlike ObsPy's, seis objects are immutable: every method
returns a new object and leaves its input unchanged, and trace data is
read-only. Everything else (reading, writing, plotting, ...) is ObsPy's.

`read()` wraps `obspy.read()`; `from_obspy()` converts without copying
data, `to_obspy()` with writable copies of the data.

`correlation_differential_times()` measures the differential times of a
catalog's pick pairs by waveform cross-correlation (HypoDD's dt.cc,
GrowClust's xcordata), in Rust; `correlation_differential_times_arrays()`
is its form for numpy arrays.

`cluster()` clusters a stream's traces by waveform similarity and finds
the shifts that line them up (`cluster_arrays()` for arrays);
`trim_to()` cuts each trace to a window around its pick or its lined-up
reference time from a clustering.

`stretching()`, `mwcs()`, `wcc()` and `dtw()` measure the relative
velocity change (dv/v) of current waveforms against a reference (coda
wave interferometry on repeating-event codas or noise correlation
functions), in Rust; each has an ``*_arrays`` form for numpy arrays.
"""

from seis.waveform._core import Stream, Trace, from_obspy, read, to_obspy
from seis.waveform._dvv import (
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
from seis.waveform._warnings import (
    CycleSkippingWarning,
    DvvWarning,
    MissingWaveformWarning,
    MissingWindowWarning,
    WaveformWarning,
)
from seis.waveform._window import (
    CLUSTER_DEFAULTS,
    CLUSTER_LIMITS,
    CLUSTER_STATUS,
    cluster,
    cluster_arrays,
    trim_to,
)
from seis.waveform._xcorr import (
    CHANNELS,
    CORRELATION_LIMITS,
    CORRELATION_STATUS,
    DEFAULTS,
    correlation_differential_times,
    correlation_differential_times_arrays,
)

#: What to cite for anything used from this package (`seis.citations`):
#: SciPy, whose filter design, detrending and tapering the trace and stream
#: methods follow. Methods are called on objects, which a scan does not
#: follow, so the package carries their papers.
__cite__ = ("virtanen2020",)

__all__ = [
    "CHANNELS",
    "CLUSTER_DEFAULTS",
    "CLUSTER_LIMITS",
    "CLUSTER_STATUS",
    "CORRELATION_LIMITS",
    "CORRELATION_STATUS",
    "DEFAULTS",
    "DVV_DEFAULTS",
    "DVV_LIMITS",
    "DVV_STATUS",
    "CycleSkippingWarning",
    "DvvWarning",
    "MissingWaveformWarning",
    "MissingWindowWarning",
    "Stream",
    "Trace",
    "WaveformWarning",
    "cluster",
    "cluster_arrays",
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
    "trim_to",
    "wcc",
    "wcc_arrays",
]
