"""Waveform inputs of the functions on arrays and on traces, one way each."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import obspy


def array_rows(data) -> list:
    """The traces of ``data``, as given: a 1-D array, the rows of a 2-D
    array, or the items of a sequence of 1-D arrays."""
    if isinstance(data, np.ndarray) and data.ndim in (1, 2):
        return [data] if data.ndim == 1 else list(data)
    if isinstance(data, np.ndarray):
        raise ValueError(f"data must be 1-D or 2-D, not {data.ndim}-D")
    return list(data)


def rates(sampling_rate, n: int) -> np.ndarray:
    """The sampling rate of each of ``n`` traces: one for all, or one each."""
    rate = np.asarray(sampling_rate, dtype=np.float64)
    if rate.ndim == 0:
        return np.full(n, float(rate))
    return np.ascontiguousarray(rate)


def split_traces(stream) -> list[obspy.Trace]:
    """The traces of a Stream, Trace or sequence of traces, split at gaps
    (masked samples)."""
    import obspy

    if isinstance(stream, obspy.Trace):
        stream = [stream]
    out = []
    for tr in stream:
        if np.ma.isMaskedArray(tr.data):
            # (of a new header: ObsPy's split adds a processing entry to its
            # input's, and can round the rate of the parts in its last digit)
            for part in obspy.Trace(tr.data, tr.stats.copy()).split():
                part.stats.sampling_rate = tr.stats.sampling_rate
                out.append(part)
        else:
            out.append(tr)
    return out
