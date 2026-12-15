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
"""

from aseis.waveform._core import Stream, Trace, from_obspy, read, to_obspy

__all__ = ["Stream", "Trace", "from_obspy", "read", "to_obspy"]
