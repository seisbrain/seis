"""Input checks shared by the program interfaces, with one message each."""

from __future__ import annotations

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
            f"{what} must be a pandas DataFrame, not {type(frame).__name__}"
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
        raise ValueError(f"{name} must be one-dimensional, not {a.ndim}-dimensional")
    return a


__all__ = ["as_1d", "require_columns"]
