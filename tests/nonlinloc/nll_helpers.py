"""Helpers shared by the NonLinLoc tests."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from hypothesis import strategies as st
from obspy.geodetics import gps2dist_azimuth

from aseis.core import grid as G
from aseis.core.proj import Projection
from aseis.core.velocity import VelocityModel
from aseis.nonlinloc import travel_time_grids

MODEL = VelocityModel.from_vp_vs_ratio(
    depth=[0.0, 5.0, 20.0], vp=[5.0, 6.0, 6.8], vp_vs=1.75
)
PROJECTION = Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 40.0 -120.0 0.0")
#: Search grid ``(shape, origin, spacing)`` around the stations (km).
SEARCH = ([21, 21, 13], [-10.0, -10.0, -1.0], [1.0, 1.0, 1.0])


def is_mapped(a: np.ndarray) -> bool:
    """True for a read-only array memory-mapped by :func:`aseis.core.grid.read_grid`."""
    base = a
    while isinstance(base, np.ndarray) and base.base is not None:
        base = base.base
    return type(base).__name__ == "MappedBuffer" and not a.flags.writeable


def stations(n: int = 8, radius: float = 15.0) -> pd.DataFrame:
    """Stations on a ring around (40, -120), one at 300 m elevation."""
    az = np.linspace(0.0, 360.0, n, endpoint=False) + 7.0
    lat, lon = PROJECTION.to_latlon(
        radius * np.sin(np.radians(az)), radius * np.cos(np.radians(az))
    )
    return pd.DataFrame(
        {
            "network": "XX",
            "station": [f"S{i:02d}" for i in range(n)],
            "latitude": lat,
            "longitude": lon,
            "elevation": [300.0] + [0.0] * (n - 1),
        }
    )


def small_grids(mode: str = "2D", **kw) -> dict:
    """Travel-time grids of the test model for :func:`stations`, by
    ``(label, phase)``."""
    kw.setdefault("grid_spacing", 0.5)
    kw.setdefault("max_depth", 14.0)
    kw.setdefault("margin", 8.0)
    return travel_time_grids(stations(), MODEL, projection=PROJECTION, mode=mode, **kw)


def pick_arrays(grids, hypocenters, origin_times, error=0.05):
    """Exact pick columns of events at ``hypocenters`` (km) from ``grids``."""
    station, phase, time, err, offsets = [], [], [], [], [0]
    for h, t0 in zip(hypocenters, origin_times, strict=True):
        for (label, p), g in grids.items():
            t = float(G.travel_time(g, *h))
            assert math.isfinite(t)
            station.append(label)
            phase.append(p)
            time.append(t0 + t)
            err.append(error if p == "P" else 2 * error)
        offsets.append(len(station))
    return dict(
        station=station,
        phase=phase,
        time=np.array(time),
        error=np.array(err),
        offsets=np.array(offsets, dtype=np.int64),
    )


def epicentral_km(lat1, lon1, lat2, lon2) -> float:
    """Distance (km) between two points."""
    assert all(math.isfinite(v) for v in (lat1, lon1, lat2, lon2))
    return gps2dist_azimuth(lat1, lon1, lat2, lon2)[0] / 1000.0


#: Characters of the random text of :meth:`Draws.text` with a generator.
TEXT_CHARS = "abcXYZ019 .-+e*$#_/\t\né\x00"
#: Seed of the samples of the statistics (success-path) tests.
SAMPLE_SEED = 20261214


class Draws:
    """
    The choices of a fuzz case builder: from hypothesis (``draw``) for the
    robustness properties, or from a seeded numpy ``rng`` for the
    statistics tests, whose samples must not depend on hypothesis's example
    sequence (which mixes in constants from local modules, so it differs
    between an editable install and a wheel, and with the modules imported).
    """

    def __init__(self, draw=None, rng=None):
        self.draw, self.rng = draw, rng

    def integer(self, lo: int, hi: int) -> int:
        if self.draw is not None:
            return self.draw(st.integers(lo, hi))
        return int(self.rng.integers(lo, hi, endpoint=True))

    def boolean(self) -> bool:
        return self.choice([False, True])

    def choice(self, items):
        if self.draw is not None:
            return self.draw(st.sampled_from(items))
        return items[int(self.rng.integers(len(items)))]

    def real(self, lo: float, hi: float) -> float:
        if self.draw is not None:
            return self.draw(st.floats(lo, hi))
        return float(self.rng.uniform(lo, hi))

    def text(self, max_size: int) -> str:
        if self.draw is not None:
            return self.draw(st.text(max_size=max_size))
        n = self.integer(0, max_size)
        return "".join(self.choice(TEXT_CHARS) for _ in range(n))

    def binary(self, max_size: int) -> bytes:
        if self.draw is not None:
            return self.draw(st.binary(max_size=max_size))
        return self.rng.bytes(self.integer(0, max_size))
