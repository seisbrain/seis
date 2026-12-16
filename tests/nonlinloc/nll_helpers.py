"""Helpers shared by the NonLinLoc tests."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import shared
from hypothesis import strategies as st
from obspy.geodetics import gps2dist_azimuth

from seis.core import grid as G
from seis.core.proj import Projection
from seis.core.velocity import layered_model
from seis.locate.nonlinloc import travel_time_angle_grids, travel_time_grids

VP = np.array([5000.0, 6000.0, 6800.0])
MODEL = layered_model([0.0, 5000.0, 20000.0], VP, VP / 1.75)
PROJECTION = Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 40.0 -120.0 0.0")
#: Search grid ``(shape, origin, spacing)`` around the stations (m).
SEARCH = ([21, 21, 13], [-10000.0, -10000.0, -1000.0], [1000.0, 1000.0, 1000.0])


def is_mapped(a: np.ndarray) -> bool:
    """True for a read-only array memory-mapped by :func:`seis.io.read_grid`."""
    base = a
    while isinstance(base, np.ndarray) and base.base is not None:
        base = base.base
    return type(base).__name__ == "MappedBuffer" and not a.flags.writeable


def stations(n: int = 8, radius: float = 15000.0) -> pd.DataFrame:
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


def small_grids(mode: str = "2D", *, angles: bool = True, **kw) -> dict:
    """Travel-time grids of the test model for :func:`stations`, by
    ``(label, phase)``, with take-off angles (Datasets) unless ``angles``
    is False (DataArrays)."""
    kw.setdefault("grid_spacing", 500.0)
    kw.setdefault("max_depth", 14000.0)
    kw.setdefault("margin", 8000.0)
    compute = travel_time_angle_grids if angles else travel_time_grids
    return compute(stations(), MODEL, projection=PROJECTION, mode=mode, **kw)


def pick_arrays(grids, hypocenters, origin_times, error=0.05):
    """Exact pick columns of events at ``hypocenters`` (m) from ``grids``."""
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


def epicentral_m(lat1, lon1, lat2, lon2) -> float:
    """Distance (m) between two points."""
    assert all(math.isfinite(v) for v in (lat1, lon1, lat2, lon2))
    return gps2dist_azimuth(lat1, lon1, lat2, lon2)[0]


#: Characters of the random text of :meth:`Draws.text` with a generator.
TEXT_CHARS = "abcXYZ019 .-+e*$#_/\t\né\x00"


class Draws(shared.Draws):
    """:class:`shared.Draws` with text and bytes."""

    def text(self, max_size: int) -> str:
        if self.draw is not None:
            return self.draw(st.text(max_size=max_size))
        n = self.integer(0, max_size)
        return "".join(self.choice(TEXT_CHARS) for _ in range(n))

    def binary(self, max_size: int) -> bytes:
        if self.draw is not None:
            return self.draw(st.binary(max_size=max_size))
        return self.rng.bytes(self.integer(0, max_size))


def with_arrays(call, *args, **kwargs):
    """``call(*args, **kwargs)`` and the arrays of its ``_locate`` call
    (:func:`locate_arrays` without its warnings; None without one), which it
    does not return; ``keep_scatter`` and ``keep_pdf``, which only the
    arrays hold, go to that call."""
    also = {k: kwargs.pop(k) for k in ("keep_scatter", "keep_pdf") if k in kwargs}
    return shared.spy_arrays(
        "seis.locate.nonlinloc.core._locate", call, *args, also=also, **kwargs
    )
