"""
Helpers the engines share: the nodes of a store (`axis()`), its sampling as
a function of distance (`rate_groups()`), and where the traces of a layered
model start and end.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from seis._seis import qseis as _qseis

#: The highest ``max_frequency`` of an engine of layered media, and its
#: default, as a fraction of a block's sampling rate: half the Nyquist
#: frequency, where the taper above it reaches the Nyquist frequency.
MAX_FREQUENCY_FRACTION = float(_qseis.MAX_FREQUENCY_FRACTION)

#: The shortest time from a trace's first sample to its first P arrival, in
#: periods of ``max_frequency``: the band-limited response rings before
#: the arrival, and the traces lose what rings more than a sample before
#: their first sample. A step loses at most 1 % of itself from one period
#: on (0.1 % from one and a half); whole-space traces lost up to 1.8 % of
#: their peak at one period.
MIN_LEAD_PERIODS = float(_qseis.MIN_LEAD_PERIODS)

#: The default lead, in periods of the lowest ``max_frequency`` of a store:
#: a step then loses 0.01 % of itself, whole-space traces lost under 0.1 %
#: of their peak, and an explosion's static displacement kilometres away,
#: far below the peak, under 1 % of itself (7 % at two periods).
LEAD_PERIODS = float(_qseis.LEAD_PERIODS)


def default_duration(vp, vs, sd, rd, d, before, rate: float) -> float:
    """1.25 times the time that the slowest wave of a model takes over each
    trace's source-receiver distance, and the time ``before`` that (s: a lead):
    the longest over the traces, in whole samples."""
    slowest = float(np.min(np.where(vs > 0.05 * vp, vs, vp)))
    if not (math.isfinite(slowest) and slowest > 0):
        raise ValueError("vp and vs must be positive")
    dz = np.abs(sd[:, None] - rd[None, :])[:, :, None]
    arrival = 1.25 * np.hypot(d[None, None, :], dz) / slowest
    return math.ceil(float(np.max(arrival + before)) * rate) / rate


def check_duration(duration: float | None, before: float) -> None:
    """Refuse a duration that ends before the first P arrival, ``before`` (s)
    after the start."""
    if duration is not None and duration <= before:
        raise ValueError(
            f"duration: {duration:g} s hold no wave, as the traces start {before:g} s "
            f"before the first P arrival (lead): add these {before:g} s to it"
        )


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
