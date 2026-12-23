"""Depths that no location found: those a program or an analyst fixed."""

from __future__ import annotations

import numpy as np

#: The QuakeML depth type of a depth that was fixed.
ASSIGNED = "operator assigned"


def repeated_depths(depth) -> np.ndarray:
    """
    Whether each event has exactly the depth that many others have, as depths
    that were fixed do: at least 10 events and 5 % of all, and four times as
    many as have the next depth above or below, which rounded depths have not.
    """
    _, at, n = np.unique(depth, return_inverse=True, return_counts=True)
    beside = np.pad(n, 1)
    beside = np.maximum(beside[:-2], beside[2:])
    fixed = (n >= 10) & (n >= 0.05 * len(at)) & (n >= 4 * beside)
    return fixed[at]


def fixed_depths(depth, depth_type) -> np.ndarray:
    """Whether the depth of each event was fixed: its ``depth_type`` says so
    (`ASSIGNED`), or many others have it (`repeated_depths()`)."""
    return (np.asarray(depth_type) == ASSIGNED) | repeated_depths(depth)
