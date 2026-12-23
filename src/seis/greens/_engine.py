"""
Helpers the engines share: the nodes of a store (`axis()`) and its
sampling as a function of distance (`rate_groups()`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike


def axis(values, name: str) -> np.ndarray:
    """The nodes ``name`` of a store as a contiguous float64 array."""
    arr = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if arr.ndim != 1 or not len(arr):
        raise ValueError(f"{name}: must be a non-empty 1-D sequence")
    return np.ascontiguousarray(arr)


def _per_distance(value, distances: np.ndarray, name: str) -> np.ndarray:
    """``value`` (None, a scalar, a callable of distance or a table of
    ``(from_distance, value)`` rows) at each distance (NaN for None)."""
    n = len(distances)
    if value is None:
        return np.full(n, np.nan)
    if callable(value):
        out = np.asarray(value(distances.copy()), dtype=np.float64)
        if out.shape == ():
            out = np.full(n, float(out))
        if out.shape != (n,):
            raise ValueError(f"{name}: the function must give one value per distance")
    elif np.ndim(value) == 0:
        out = np.full(n, float(value))
    else:
        table = np.asarray(value, dtype=np.float64)
        if table.ndim != 2 or table.shape[1] != 2 or not len(table):
            raise ValueError(
                f"{name}: give a number, a function of distance or (from_distance, "
                "value) rows"
            )
        if np.any(np.diff(table[:, 0]) <= 0):
            raise ValueError(f"{name}: the table's distances must increase strictly")
        if distances.min() < table[0, 0]:
            raise ValueError(
                f"{name}: the table does not cover distance {distances.min()}"
            )
        out = table[np.searchsorted(table[:, 0], distances, side="right") - 1, 1]
    if not np.all(np.isfinite(out) & (out > 0)):
        raise ValueError(f"{name}: must be finite and positive")
    return out


def rate_groups(
    distances: ArrayLike,
    sampling_rate: float | Callable | Sequence | None,
    duration: float | Callable | Sequence | None = None,
) -> list[tuple[np.ndarray, float, float | None]]:
    """
    Group distances by sampling rate and duration.

    Parameters
    ----------
    distances : sequence of float
        The distances of a store (m).
    sampling_rate : float, callable or table
        Hz: a number, a function of a distance array giving one rate per
        distance, or ``(from_distance, rate)`` rows (each rate from its
        distance to the next row's).
    duration : float, callable or table, optional
        Trace duration (s), given the same ways; None leaves it to the
        engine.

    Returns
    -------
    list of (numpy.ndarray, float, float or None)
        One entry per run of consecutive distances of one (rate,
        duration), in order: the indices of its distances, the rate and
        the duration. Runs do not interleave, so neither do the blocks
        made from them.
    """
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 1 or not len(d):
        raise ValueError("distances: must be a non-empty 1-D sequence")
    rates = _per_distance(sampling_rate, d, "sampling_rate")
    if np.isnan(rates).any():
        raise ValueError("sampling_rate is required")
    durations = _per_distance(duration, d, "duration")
    runs: list[tuple[list[int], float, float | None]] = []
    for i, (rate, dur) in enumerate(
        zip(rates.tolist(), durations.tolist(), strict=True)
    ):
        key = (rate, None if math.isnan(dur) else dur)
        if runs and runs[-1][1:] == key:
            runs[-1][0].append(i)
        else:
            runs.append(([i], *key))
    return [(np.array(idx), rate, dur) for idx, rate, dur in runs]
