"""The waveform arguments of the functions on arrays, one way each."""

from __future__ import annotations

import numpy as np


def unmasked(values) -> np.ndarray:
    """``values`` as float64, not copied if they are that already; masked ones
    become NaN."""
    if np.ma.isMaskedArray(values):
        return np.ma.filled(values.astype(np.float64), np.nan)
    return np.asarray(values, dtype=np.float64)


def traces(data) -> list[np.ndarray]:
    """The traces of ``data`` (a 1-D array, the rows of a 2-D array or the
    items of a sequence of 1-D arrays), each `unmasked()`."""
    if isinstance(data, np.ndarray) and data.ndim not in (1, 2):
        raise ValueError(f"data: must be 1-D or 2-D, got {data.ndim}-D")
    rows = [data] if isinstance(data, np.ndarray) and data.ndim == 1 else data
    return [unmasked(row) for row in rows]


def rates(sampling_rate, n: int) -> np.ndarray:
    """The sampling rate of each of ``n`` traces: one for all, or one each."""
    rate = np.asarray(sampling_rate, dtype=np.float64)
    if rate.ndim == 0:
        return np.full(n, float(rate))
    return np.ascontiguousarray(rate)
