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


def best_time(f, *, rounds: int = 5, min_seconds: float = 0.05) -> float:
    """
    The best seconds per call of ``f()`` over ``rounds`` rounds, each
    calling it until ``min_seconds`` have passed: one disturbed round, or
    a coarse clock, cannot decide a comparison.
    """
    best = math.inf
    for _ in range(rounds):
        calls, start = 0, time.perf_counter()
        while True:
            f()
            calls += 1
            elapsed = time.perf_counter() - start
            if elapsed >= min_seconds:
                break
        best = min(best, elapsed / calls)
    return best
