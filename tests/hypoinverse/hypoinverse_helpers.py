"""Shared inputs for the Hypoinverse tests."""

from __future__ import annotations

import math

import numpy as np

from seis.locate.hypoinverse import CrustModel

LAT0, LON0 = 38.5, -122.5
M_PER_DEG = 111190.0


def layered() -> CrustModel:
    return CrustModel.layered(
        np.array([5000.0, 6000.0, 6700.0, 7800.0]),
        np.array([0.0, 4000.0, 15000.0, 30000.0]),
    )


def network(n: int = 12, radius: float = 40000.0):
    """Station coordinates on a ring (radius in m) plus a centre station."""
    ang = np.linspace(0.0, 2 * math.pi, n - 1, endpoint=False)
    x = np.concatenate([[3000.0], radius * np.sin(ang)])
    y = np.concatenate([[2000.0], radius * np.cos(ang)])
    lat = LAT0 + y / M_PER_DEG
    lon = LON0 + x / (M_PER_DEG * math.cos(math.radians(LAT0)))
    return lat, lon, np.zeros(n)


def distances(elat: float, elon: float, lat, lon) -> np.ndarray:
    """Distances (m) from an epicentre on Hypoinverse's transverse Mercator grid
    (Clarke 1866, ``utmcal.for``)."""
    e2 = 0.00676866
    ep2 = e2 / (1.0 - e2)

    def arc(deg):
        r = np.radians(deg)
        harmonics = -16216.94 * np.sin(2 * r) + 17.21 * np.sin(4 * r)
        return 111132.0894 * deg + harmonics - 0.02 * np.sin(6 * r)

    phi = np.radians(lat)
    n = 6378206.4 / np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
    t, c = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2
    a = np.radians(np.asarray(lon) - elon) * np.cos(phi)
    x5 = 5 - 18 * t + t**2 + 72 * c - 58 * ep2
    y4 = 5 - t + 9 * c + 4 * c**2
    y6 = 61 - 58 * t + t**2 + 600 * c - 330 * ep2
    x = n * (a + (1 - t + c) * a**3 / 6 + x5 * a**5 / 120)
    y = n * np.tan(phi) * (a**2 / 2 + y4 * a**4 / 24 + y6 * a**6 / 720)
    return np.hypot(x, y + arc(np.asarray(lat)) - arc(elat))


def exact_picks(model: CrustModel, hypocenters, vp_vs_ratio: float = 1.73, n: int = 12):
    """P and S picks of every station for (lat, lon, depth, time) events."""
    lat, lon, elev = network(n)
    station, phase, time, offsets = [], [], [], [0]
    for elat, elon, depth, t0 in hypocenters:
        ray = model.ray(distances(elat, elon, lat, lon), np.full(n, depth), elev)
        assert ray["valid"].all()
        for j in range(n):
            for code, scale in ((0, 1.0), (1, vp_vs_ratio)):
                station.append(j)
                phase.append(code)
                time.append(t0 + scale * ray["time"][j])
        offsets.append(len(station))
    return dict(
        station_latitude=lat,
        station_longitude=lon,
        station_elevation=elev,
        event_offsets=np.array(offsets, dtype=np.int64),
        pick_station=np.array(station, dtype=np.int64),
        pick_phase=np.array(phase, dtype=np.int64),
        pick_time=np.array(time),
        pick_weight_code=np.zeros(len(station), dtype=np.int64),
    )


#: Convergence limits tight enough to recover exact hypocenters.
TIGHT = {"dquit": 1.0, "drqt": 1e-6}

T0 = 1.6e9
EVENTS = [
    (38.52, -122.47, 7000.0, T0),
    (38.45, -122.55, 12000.0, T0 + 100.0),
    (38.55, -122.52, 3000.0, T0 + 200.0),
]
