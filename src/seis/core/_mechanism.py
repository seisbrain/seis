"""
Moment tensors of focal mechanisms, in QuakeML's r, t, p order (r up, t
south, p east), for `seis.greens` and `seis.examples`.
"""

from __future__ import annotations

import numpy as np

from seis._seis import common


def tensor_from_planes(strike: float, dip: float, rake: float, m0: float) -> np.ndarray:
    """
    The moment tensor (N·m) of a double couple of seismic moment ``m0``
    (N·m), in QuakeML's r, t, p order (Aki and Richards, 2002, box 4.4).
    """
    row = np.array([[strike], [dip], [rake], [m0]], dtype=np.float64)
    return common.double_couples(*row)[0]
