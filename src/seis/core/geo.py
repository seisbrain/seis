"""
Small geographic helpers shared by the Python layers: longitude wrapping,
spherical distances, and WGS84 geodesic distances and azimuths
(`gps2dist_azimuth()`, a vectorized ``obspy.geodetics.gps2dist_azimuth``).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from seis.citations import cite

#: Radius (m) of the sphere of `distance()`, `ecef()` and
#: `degrees_to_metres()`.
EARTH_RADIUS = 6371000.0


def wrap_longitude(longitude):
    """
    Longitudes wrapped into [-180, 180) degrees (a float for a scalar, an
    array otherwise); values already in range are returned unchanged (bit
    for bit), NaN stays NaN.
    """
    lon = np.asarray(longitude, dtype=np.float64)
    inside = (lon >= -180.0) & (lon < 180.0)
    wrapped = np.mod(lon + 180.0, 360.0)
    # A value a rounding error below -180 (mod 360) gives exactly 360.
    wrapped = np.where(wrapped >= 360.0, 0.0, wrapped) - 180.0
    out = np.where(inside | np.isnan(lon), lon, wrapped)
    return float(out) if out.ndim == 0 else out


def distance(lat1, lon1, lat2, lon2) -> np.ndarray:
    """
    Great-circle distances (m) on the sphere of `EARTH_RADIUS` between
    points in degrees (arrays broadcast; haversine formula).
    """
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class DistanceAzimuth(NamedTuple):
    """What `gps2dist_azimuth()` gives."""

    #: Between the points (m).
    distance: np.ndarray
    #: From point 1 to point 2 (degrees clockwise from north).
    azimuth: np.ndarray
    #: The azimuth at point 2 plus 180 (degrees).
    back_azimuth: np.ndarray


@cite("karney2013")
def gps2dist_azimuth(lat1, lon1, lat2, lon2) -> DistanceAzimuth:
    """
    Return the distance, azimuth and back azimuth between points on the WGS84 ellipsoid.

    ``obspy.geodetics.gps2dist_azimuth`` for every pair of points (with
    GeographicLib; Karney's algorithm, in Rust, on seis's thread pool), so
    nearly antipodal pairs are solved too.

    Parameters
    ----------
    lat1, lon1 : array_like of float
        Latitude and longitude of point 1 (degrees).
    lat2, lon2 : array_like of float
        Latitude and longitude of point 2 (degrees); all four broadcast.

    Returns
    -------
    distance : numpy.ndarray
        Distance (m). This and the others are float64 arrays of the broadcast
        shape (0-d for scalars), NaN where a coordinate is NaN or infinite or a
        latitude lies outside [-90, 90].
    azimuth : numpy.ndarray
        From point 1 to point 2 (degrees clockwise from north, in [0, 360)).
    back_azimuth : numpy.ndarray
        The azimuth at point 2 plus 180 (degrees, in [0, 360]).
    """
    from seis._seis import common

    arrays = np.broadcast_arrays(
        *(np.asarray(x, dtype=np.float64) for x in (lat1, lon1, lat2, lon2))
    )
    shape = arrays[0].shape
    if len(shape) != 1:  # (1-D inputs, broadcast ones too, are read in place)
        arrays = [a.reshape(-1) for a in arrays]
    return DistanceAzimuth(
        *(out.reshape(shape) for out in common.wgs84_inverse(*arrays))
    )


def ecef(latitude, longitude, depth) -> np.ndarray:
    """
    Cartesian coordinates (m, shape ``(n, 3)``) of points at a latitude,
    longitude (degrees) and depth (m below the sphere of `EARTH_RADIUS`).
    """
    p, lam = np.radians(latitude), np.radians(longitude)
    r = EARTH_RADIUS - np.asarray(depth, dtype=np.float64)
    return np.column_stack(
        [r * np.cos(p) * np.cos(lam), r * np.cos(p) * np.sin(lam), r * np.sin(p)]
    )


def degrees_to_metres(degrees):
    """
    Arc lengths (m) on the sphere of `EARTH_RADIUS` of angles in degrees
    (``obspy.geodetics.degrees2kilometers`` in metres).
    """
    return np.radians(np.asarray(degrees, dtype=np.float64)) * EARTH_RADIUS


def metres_to_degrees(metres):
    """
    Angles (degrees) of arc lengths in metres on the sphere of
    `EARTH_RADIUS` (``obspy.geodetics.kilometers2degrees`` of metres).
    """
    return np.degrees(np.asarray(metres, dtype=np.float64) / EARTH_RADIUS)


def azimuthal_gaps(event: np.ndarray, azimuth: np.ndarray, n: int) -> np.ndarray:
    """The largest gap (degrees) between the azimuths of each of ``n`` events,
    360 for one without any. ``event`` is the event of each azimuth."""
    gaps = np.full(n, 360.0)
    order = np.lexsort((azimuth, event))
    event, azimuth = event[order], azimuth[order]
    bounds = np.flatnonzero(np.diff(event)) + 1
    for e, a in zip(np.split(event, bounds), np.split(azimuth, bounds), strict=True):
        if len(a):
            gaps[e[0]] = np.diff(np.append(a, a[0] + 360.0)).max()
    return gaps


__all__ = [
    "EARTH_RADIUS",
    "azimuthal_gaps",
    "degrees_to_metres",
    "distance",
    "ecef",
    "gps2dist_azimuth",
    "metres_to_degrees",
    "wrap_longitude",
]
