"""Shared data for the GrowClust tests."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from obspy import Catalog, UTCDateTime
from obspy.core.event import Event, Origin

from aseis.growclust import Projection, TravelTimeGrid, TravelTimeTables
from aseis.testing import DEFAULT_MODEL

COMMENT = re.compile(
    r"GrowClust cluster (\d+) with (\d+) events; (\d+) pairs, (\d+) P and (\d+) S "
    r"differential times; rms P (\S+) s, rms S (\S+) s"
)


def small_tables(**params) -> TravelTimeTables:
    """Tables of the default synthetic model for short distances."""
    depth, vp = DEFAULT_MODEL.nodes(60.0, "P")
    _, vs = DEFAULT_MODEL.nodes(60.0, "S")
    grid = dict(tt_dep1=30.0, tt_ddep=1.0, tt_del1=60.0, tt_ddel=2.0)
    return TravelTimeTables(depth, vp, vs, **{**grid, **params})


def cluster_arrays(n_events=8, n_stations=10, seed=0, noise=0.002):
    """
    Events within a kilometre, stations around them, and P and S
    differential times (t1 - t2) for every event pair at every station,
    computed from the tables of ``small_tables``. Returns the arrays of
    ``relocate_arrays`` (without tables) and the true locations.
    """
    rng = np.random.default_rng(seed)
    tables = small_tables()
    lat0, lon0 = 35.0, -117.0
    km = 111.19492664455873
    coslat = np.cos(np.radians(lat0))
    x, y = rng.uniform(-0.5, 0.5, (2, n_events))
    z = rng.uniform(7.0, 9.0, n_events)
    true_lat, true_lon = lat0 + y / km, lon0 + x / (km * coslat)
    ang = np.linspace(0, 2 * np.pi, n_stations, endpoint=False)
    rad = rng.uniform(5.0, 40.0, n_stations)
    sx, sy = rad * np.sin(ang), rad * np.cos(ang)
    st_lat, st_lon = lat0 + sy / km, lon0 + sx / (km * coslat)

    dist_axis, depth_axis = tables.distance, tables.depth

    def tt(table, d, dep):
        # Bilinear interpolation in the tables (as GrowClust does).
        i = np.clip(np.searchsorted(dist_axis, d) - 1, 0, len(dist_axis) - 2)
        j = np.clip(np.searchsorted(depth_axis, dep) - 1, 0, len(depth_axis) - 2)
        u = (d - dist_axis[i]) / (dist_axis[i + 1] - dist_axis[i])
        v = (dep - depth_axis[j]) / (depth_axis[j + 1] - depth_axis[j])
        return (
            (1 - u) * (1 - v) * table[i, j]
            + u * (1 - v) * table[i + 1, j]
            + (1 - u) * v * table[i, j + 1]
            + u * v * table[i + 1, j + 1]
        )

    rows = []
    for a in range(n_events):
        for b in range(a + 1, n_events):
            for k in range(n_stations):
                da = np.hypot(sx[k] - x[a], sy[k] - y[a])
                db = np.hypot(sx[k] - x[b], sy[k] - y[b])
                for phase, table in ((1, tables.p), (2, tables.s)):
                    dt = tt(table, da, z[a]) - tt(table, db, z[b])
                    rows.append((a, b, k, phase, dt + rng.normal(0, noise), 0.9))
    e1, e2, st, ph, dt, w = (np.array(c) for c in zip(*rows, strict=True))
    arrays = dict(
        time=1.7e9 + 3600.0 * np.arange(n_events),
        latitude=true_lat + rng.normal(0, 0.5, n_events) / km,
        longitude=true_lon + rng.normal(0, 0.5, n_events) / (km * coslat),
        depth=z + rng.normal(0, 0.5, n_events),
        station_latitude=st_lat,
        station_longitude=st_lon,
        station_elevation=np.zeros(n_stations),
        event1=e1.astype(np.int64),
        event2=e2.astype(np.int64),
        station=st.astype(np.int64),
        phase=ph.astype(np.int64),
        dt=dt,
        rxcor=w,
    )
    truth = dict(latitude=true_lat, longitude=true_lon, depth=z)
    return arrays, truth


#: The laterally heterogeneous medium of the GrowClust3D tests (as in the
#: crate's ``tests/common/three_d.rs``): P velocity 6 km/s scaled by
#: ``1 + GRADIENT * x_mid / 30`` where ``x_mid`` is the path's mid-point x.
VP = 6.0
VPVS = 1.732
GRADIENT = 0.4


def true_time(x, y, z, sx, sy):
    """P travel time (s) from (x, y, z) km to a station at (sx, sy) km."""
    d = np.sqrt((x - sx) ** 2 + (y - sy) ** 2 + z**2)
    return d / (VP * (1.0 + GRADIENT * (x + sx) / 2.0 / 30.0))


def heterogeneous_dataset(n_events=12, n_stations=8, seed=3, noise=0.002):
    """
    An ObsPy catalog (events in a 3 km cluster at 8 km depth, catalog
    errors up to 0.6 km), a station DataFrame, P and S differential times
    (t1 - t2) from the true field with correlations ``cc``, float32 P
    volume grids of the field by ``("XX.Snn", "P")``, the projection and
    the true projected positions.
    """

    proj = Projection("tmerc", "WGS84", 36.0, -117.0, 20.0)
    rng = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, n_stations, endpoint=False)
    rad = 15.0 + 10.0 * (np.arange(n_stations) % 3)
    sx, sy = rad * np.cos(ang), rad * np.sin(ang)
    true = rng.uniform(-1.5, 1.5, (n_events, 3)) + np.array([0.0, 0.0, 8.0])
    cat_xyz = true + rng.uniform(-0.6, 0.6, (n_events, 3))
    lat, lon = proj.inverse(cat_xyz[:, 0].copy(), cat_xyz[:, 1].copy())
    slat, slon = proj.inverse(sx, sy)
    catalog = Catalog()
    t0 = UTCDateTime(2020, 1, 1)
    for i in range(n_events):
        o = Origin(
            time=t0 + 60.0 * i,
            latitude=float(lat[i]),
            longitude=float(lon[i]),
            depth=float(cat_xyz[i, 2] * 1000.0),
        )
        e = Event(resource_id=f"smi:local/e{i}", origins=[o])
        e.preferred_origin_id = o.resource_id
        catalog.append(e)
    names = [f"S{k:02d}" for k in range(n_stations)]
    stations = pd.DataFrame(
        dict(
            network="XX",
            station=names,
            latitude=slat,
            longitude=slon,
            elevation=0.0,
        )
    )
    rows = []
    for a in range(n_events):
        for b in range(a + 1, n_events):
            for k in range(n_stations):
                ta = true_time(*true[a], sx[k], sy[k])
                tb = true_time(*true[b], sx[k], sy[k])
                for phase, f in (("P", 1.0), ("S", VPVS)):
                    dt = (ta - tb) * f + rng.normal(0, noise)
                    cc = 0.7 + 0.25 * rng.uniform()
                    rows.append(
                        (
                            f"smi:local/e{a}",
                            f"smi:local/e{b}",
                            "XX",
                            names[k],
                            phase,
                            dt,
                            1.0,
                            cc,
                        )
                    )
    dts = pd.DataFrame(
        rows,
        columns=[
            "event_id_1",
            "event_id_2",
            "network",
            "station",
            "phase",
            "dt",
            "weight",
            "cc",
        ],
    )
    gx = -6.0 + 0.25 * np.arange(49)
    gz = 0.5 * np.arange(41)
    X, Y, Z = np.meshgrid(gx, gx, gz, indexing="ij")
    grids = {
        (f"XX.{names[k]}", "P"): TravelTimeGrid(
            data=true_time(X, Y, Z, sx[k], sy[k]).astype(np.float32),
            origin=(-6.0, -6.0, 0.0),
            spacing=(0.25, 0.25, 0.5),
            projection=proj,
        )
        for k in range(n_stations)
    }
    return dict(
        catalog=catalog,
        stations=stations,
        dts=dts,
        grids=grids,
        projection=proj,
        true_xyz=true,
        station_xy=np.column_stack([sx, sy]),
    )


def relative_error(xyz, true_xyz):
    """RMS (km) of centroid-relative position errors."""
    a = xyz - xyz.mean(axis=0)
    b = true_xyz - true_xyz.mean(axis=0)
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


#: Any float, the non-finite values included.
ANY_FLOAT = st.floats(allow_nan=True, allow_infinity=True, width=64)
#: The values a seeded ``Draws`` takes for "any float".
SPECIAL_FLOATS = (np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0, 1e-300, 1e300, -1e300)
#: The seed of the statistics tests' samples.
SAMPLE_SEED = 20261214


class Draws:
    """
    The choices of a fuzz case builder: from hypothesis (``draw``) for the
    robustness properties, or from a seeded numpy ``rng`` for the
    statistics tests, whose samples must not depend on hypothesis's example
    sequence (it mixes in constants from local modules, so it differs
    between an editable install and a wheel, and with the modules
    imported before).
    """

    def __init__(self, draw=None, rng=None):
        assert (draw is None) != (rng is None)
        self.draw, self.rng = draw, rng

    def integer(self, lo: int, hi: int) -> int:
        if self.draw is not None:
            return self.draw(st.integers(lo, hi))
        return int(self.rng.integers(lo, hi, endpoint=True))

    def boolean(self) -> bool:
        return self.choice([False, True])

    def choice(self, items):
        items = list(items)
        if self.draw is not None:
            return self.draw(st.sampled_from(items))
        return items[int(self.rng.integers(len(items)))]

    def real(self, lo: float, hi: float) -> float:
        if self.draw is not None:
            return self.draw(st.floats(lo, hi))
        return float(self.rng.uniform(lo, hi))

    def any_real(self) -> float:
        """Any float (finite or not)."""
        if self.draw is not None:
            return self.draw(ANY_FLOAT)
        if self.boolean():
            return self.choice(SPECIAL_FLOATS)
        return float(self.rng.normal(0.0, 1e3))

    def reals(self, shape, lo: float, hi: float, dtype=np.float64) -> np.ndarray:
        """An array of floats in [lo, hi]."""
        if self.draw is not None:
            width = 32 if dtype == np.float32 else 64
            return self.draw(
                arrays(dtype, shape, elements=st.floats(lo, hi, width=width))
            )
        return self.rng.uniform(lo, hi, shape).astype(dtype)

    def any_reals(self, n: int) -> np.ndarray:
        """An array of any floats."""
        if self.draw is not None:
            return self.draw(arrays(np.float64, n, elements=ANY_FLOAT))
        return np.array([self.any_real() for _ in range(n)], dtype=np.float64)

    def integers(self, n: int, lo: int, hi: int) -> np.ndarray:
        """An int64 array of integers in [lo, hi]."""
        if self.draw is not None:
            return self.draw(arrays(np.int64, n, elements=st.integers(lo, hi)))
        return self.rng.integers(lo, hi, n, endpoint=True, dtype=np.int64)

    def options(self, builders: dict) -> dict:
        """Each optional keyword included or not (``fixed_dictionaries``
        with only optional keys); ``builders`` map names to functions of
        this object."""
        return {k: make(self) for k, make in builders.items() if self.boolean()}


def seeded_cases(build, n: int, seed: int = SAMPLE_SEED) -> list:
    """``n`` cases of ``build(Draws)`` from one seeded generator."""
    d = Draws(rng=np.random.default_rng(seed))
    return [build(d) for _ in range(n)]
