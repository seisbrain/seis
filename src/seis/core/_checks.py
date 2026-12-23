"""
Input checks shared by the program interfaces. Their messages have the form of
the crate ``seis-check``: ``<name>[<row>]: <rule>, got <value>``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd


def require_columns(frame, columns: Iterable[str], what: str) -> None:
    """
    ``TypeError`` unless ``frame`` is a DataFrame, ``ValueError`` naming the
    missing ones unless it has all of ``columns``; ``what`` names the table
    in the messages (e.g. ``"differential times"``).
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(
            f"{what}: must be a pandas DataFrame, got {type(frame).__name__}"
        )
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{what} table is missing columns {missing}")


def as_1d(x, dtype, name: str) -> np.ndarray | None:
    """
    ``x`` as a one-dimensional array of ``dtype`` (no copy when it already
    is one), None for None; ``ValueError`` for another dimension.
    """
    if x is None:
        return None
    a = np.asarray(x, dtype=dtype)
    if a.ndim != 1:
        raise ValueError(f"{name}: must be one-dimensional, got {a.ndim}-dimensional")
    return a


def positive(name: str, value) -> float:
    """``value`` as a float, ``ValueError`` unless it is finite and above 0."""
    v = float(value)
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name}: must be finite and positive, got {v}")
    return v


def not_negative(name: str, value) -> float:
    """``value`` as a float, ``ValueError`` unless it is finite and at least 0."""
    v = float(value)
    if not (math.isfinite(v) and v >= 0):
        raise ValueError(f"{name}: must be finite and not negative, got {v}")
    return v


__all__ = ["as_1d", "not_negative", "positive", "require_columns"]
