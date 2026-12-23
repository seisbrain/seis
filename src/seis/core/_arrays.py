"""Arrays that users give, with their masked values as NaN."""

from __future__ import annotations

import numpy as np


def unmasked(values) -> np.ndarray:
    """``values`` as float64, not copied if they are that already; masked ones
    become NaN."""
    if np.ma.isMaskedArray(values):
        return np.ma.filled(values.astype(np.float64), np.nan)
    return np.asarray(values, dtype=np.float64)
