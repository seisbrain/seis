"""
Timing for the speed tests: wall time (``time.perf_counter``, fine on every
platform, where ``process_time`` ticks in 15.6 ms steps on Windows), best of
several rounds, each repeating the call until it lasts long enough to
measure. Speed tests compare two such times taken in the same process, so
the machine's speed and load cancel; no test bounds a time in seconds.
"""

from __future__ import annotations

import math
import time


def _round(f, min_seconds: float) -> float:
    """Seconds per call of ``f()``, called until ``min_seconds`` passed."""
    calls, start = 0, time.perf_counter()
    while True:
        f()
        calls += 1
        elapsed = time.perf_counter() - start
        if elapsed >= min_seconds:
            return elapsed / calls


def best_time(f, *, rounds: int = 5, min_seconds: float = 0.05) -> float:
    """
    The best seconds per call of ``f()`` over ``rounds`` rounds, each
    calling it until ``min_seconds`` have passed: one disturbed round, or
    a coarse clock, cannot decide a comparison.
    """
    return min(_round(f, min_seconds) for _ in range(rounds))


def best_times(*fs, rounds: int = 7, min_seconds: float = 0.05) -> list[float]:
    """
    `best_time()` of each of ``fs``, their rounds interleaved: a slow
    stretch of a shared machine (another job, a throttled CPU) slows a
    round of each, not every round of one, so it cannot decide a ratio.
    """
    best = [math.inf] * len(fs)
    for _ in range(rounds):
        for i, f in enumerate(fs):
            best[i] = min(best[i], _round(f, min_seconds))
    return best
