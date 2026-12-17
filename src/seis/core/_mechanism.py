"""
Moment tensors of focal mechanisms, in QuakeML's r, t, p order (r up, t
south, p east), for `seis.greens` and `seis.examples`.
"""

from __future__ import annotations

import numpy as np


def tensor_from_planes(strike: float, dip: float, rake: float, m0: float) -> np.ndarray:
    """
    The moment tensor (N·m) of a double couple of seismic moment ``m0``
    (N·m), in QuakeML's r, t, p order (Aki and Richards, 2002, box 4.4).
    """
    s, d, r = np.radians(np.array([strike, dip, rake], dtype=np.float64))
    xx = -m0 * (
        np.sin(d) * np.cos(r) * np.sin(2 * s)
        + np.sin(2 * d) * np.sin(r) * np.sin(s) ** 2
    )
    xy = m0 * (
        np.sin(d) * np.cos(r) * np.cos(2 * s)
        + 0.5 * np.sin(2 * d) * np.sin(r) * np.sin(2 * s)
    )
    xz = -m0 * (
        np.cos(d) * np.cos(r) * np.cos(s) + np.cos(2 * d) * np.sin(r) * np.sin(s)
    )
    yy = m0 * (
        np.sin(d) * np.cos(r) * np.sin(2 * s)
        - np.sin(2 * d) * np.sin(r) * np.cos(s) ** 2
    )
    yz = -m0 * (
        np.cos(d) * np.cos(r) * np.sin(s) - np.cos(2 * d) * np.sin(r) * np.cos(s)
    )
    zz = m0 * np.sin(2 * d) * np.sin(r)
    # x north, y east, z down -> r up, t south, p east
    return np.array([zz, xx, yy, xz, -yz, -xy])
