"""The default spacing of travel-time tables, by the width of the network."""

from __future__ import annotations

import numpy as np

from seis.core.proj import _centre_projection

#: The spacing (m) for a wide network, the smallest one, and how many of them a
#: small network is wide.
WIDEST, _FINEST, _ACROSS = 500.0, 20.0, 50


def default_spacing(x: np.ndarray, y: np.ndarray) -> float:
    """The spacing (m) for stations at ``x`` and ``y`` (m): a fiftieth of the longer
    side of the box around them, within its limits."""
    width = float(max(np.ptp(x), np.ptp(y)))
    if not width:  # (all at one place)
        return WIDEST
    # (rounded, as a projection moves the stations by less than a mm)
    return min(max(round(width / _ACROSS, 3), _FINEST), WIDEST)


def spacing_around(lat: np.ndarray, lon: np.ndarray) -> float:
    """`default_spacing()` of stations at ``lat`` and ``lon`` (degrees), leaving
    out those without a place."""
    places = np.column_stack([lat, lon]).astype(np.float64)
    places = np.unique(places[np.isfinite(places).all(axis=1)], axis=0)
    if len(places) < 2:
        return WIDEST
    try:
        projection = _centre_projection(*places.T)
    except ValueError:  # (as wide as the globe)
        return WIDEST
    return default_spacing(*projection.to_xy(*places.T))
