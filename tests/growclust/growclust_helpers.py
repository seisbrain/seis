"""Shared data for the GrowClust tests."""

from __future__ import annotations

import re
from functools import partial

import numpy as np
import pandas as pd
import shared
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from obspy import Catalog, UTCDateTime
from obspy.core.event import Event, Origin

import seis.io as sio
from seis.core.grid import make_grid, station_label
from seis.core.proj import Projection
from seis.core.velocity import layer_nodes
from seis.examples import DEFAULT_MODEL
from seis.locate.growclust import TravelTimeTables

COMMENT = re.compile(
    r"GrowClust cluster (\d+) with (\d+) events; (\d+) pairs, (\d+) P and (\d+) S "
    r"differential times; rms P (\S+) s, rms S (\S+) s"
)


def small_tables(**params) -> TravelTimeTables:
    """Tables of the default synthetic model for short distances."""
    depth, vp = layer_nodes(DEFAULT_MODEL, 60000.0, "P")
    _, vs = layer_nodes(DEFAULT_MODEL, 60000.0, "S")
    grid = dict(
        max_depth=30000.0,
        depth_spacing=1000.0,
        max_distance=60000.0,
        distance_spacing=2000.0,
    )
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
    deg = 111194.92664455873  # m per degree
    coslat = np.cos(np.radians(lat0))
    x, y = rng.uniform(-500.0, 500.0, (2, n_events))
    z = rng.uniform(7000.0, 9000.0, n_events)
    true_lat, true_lon = lat0 + y / deg, lon0 + x / (deg * coslat)
    ang = np.linspace(0, 2 * np.pi, n_stations, endpoint=False)
    rad = rng.uniform(5000.0, 40000.0, n_stations)
    sx, sy = rad * np.sin(ang), rad * np.cos(ang)
    st_lat, st_lon = lat0 + sy / deg, lon0 + sx / (deg * coslat)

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
                for phase, table in ((0, tables.p), (1, tables.s)):
                    dt = tt(table, da, z[a]) - tt(table, db, z[b])
                    rows.append((a, b, k, phase, dt + rng.normal(0, noise), 0.9))
    e1, e2, st, ph, dt, w = (np.array(c) for c in zip(*rows, strict=True))
    arrays = dict(
        time=1.7e9 + 3600.0 * np.arange(n_events),
        latitude=true_lat + rng.normal(0, 500.0, n_events) / deg,
        longitude=true_lon + rng.normal(0, 500.0, n_events) / (deg * coslat),
        depth=z + rng.normal(0, 500.0, n_events),
        station_latitude=st_lat,
        station_longitude=st_lon,
        station_elevation=np.zeros(n_stations),
        event_1=e1.astype(np.int64),
        event_2=e2.astype(np.int64),
        station=st.astype(np.int64),
        phase=ph.astype(np.int64),
        dt=dt,
        cc=w,
    )
    truth = dict(latitude=true_lat, longitude=true_lon, depth=z)
    return arrays, truth


#: The laterally heterogeneous medium of the GrowClust3D tests (as in the
#: crate's ``tests/common/three_d.rs``): P velocity 6000 m/s scaled by
#: ``1 + GRADIENT * x_mid / 30000`` where ``x_mid`` is the path's mid-point
#: x (m).
VP = 6000.0
VPVS = 1.732
GRADIENT = 0.4


def true_time(x, y, z, sx, sy):
    """P travel time (s) from (x, y, z) m to a station at (sx, sy) m."""
    d = np.sqrt((x - sx) ** 2 + (y - sy) ** 2 + z**2)
    return d / (VP * (1.0 + GRADIENT * (x + sx) / 2.0 / 30000.0))


def heterogeneous_dataset(n_events=12, n_stations=8, seed=3, noise=0.002):
    """
    An ObsPy catalog (events in a 3000 m cluster at 8000 m depth, catalog
    errors up to 600 m), a station DataFrame, P and S differential times
    (t1 - t2) from the true field with correlations ``cc``, float32 P
    ``TIME`` grids of the field (:mod:`seis.core.grid`) by
    ``("XX_Snn_--", "P")``, the projection and the true projected
    positions.
    """

    proj = Projection.from_proj("tmerc", "WGS84", 36.0, -117.0, 20.0)
    rng = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, n_stations, endpoint=False)
    rad = 15000.0 + 10000.0 * (np.arange(n_stations) % 3)
    sx, sy = rad * np.cos(ang), rad * np.sin(ang)
    true = rng.uniform(-1500.0, 1500.0, (n_events, 3)) + np.array([0.0, 0.0, 8000.0])
    cat_xyz = true + rng.uniform(-600.0, 600.0, (n_events, 3))
    lat, lon = proj.to_latlon(cat_xyz[:, 0], cat_xyz[:, 1])
    slat, slon = proj.to_latlon(sx, sy)
    catalog = Catalog()
    t0 = UTCDateTime(2020, 1, 1)
    for i in range(n_events):
        o = Origin(
            time=t0 + 60.0 * i,
            latitude=float(lat[i]),
            longitude=float(lon[i]),
            depth=float(cat_xyz[i, 2]),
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
                            "",
                            "HHZ",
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
            "location",
            "channel",
            "phase",
            "dt",
            "weight",
            "cc",
        ],
    )
    gx = -6000.0 + 250.0 * np.arange(49)
    gz = 500.0 * np.arange(41)
    X, Y, Z = np.meshgrid(gx, gx, gz, indexing="ij")
    grids = {
        (station_label("XX", names[k]), "P"): make_grid(
            true_time(X, Y, Z, sx[k], sy[k]).astype(np.float32),
            origin=(-6000.0, -6000.0, 0.0),
            spacing=(250.0, 250.0, 500.0),
            grid_type="TIME",
            projection=proj,
            station=station_label("XX", names[k]),
            source=(sx[k], sy[k], 0.0),
            phase="P",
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
    """RMS (m) of centroid-relative position errors."""
    a = xyz - xyz.mean(axis=0)
    b = true_xyz - true_xyz.mean(axis=0)
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


#: Any float, the non-finite values included.
ANY_FLOAT = st.floats(allow_nan=True, allow_infinity=True, width=64)
#: The values a seeded ``Draws`` takes for "any float".
SPECIAL_FLOATS = (np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0, 1e-300, 1e300, -1e300)


class Draws(shared.Draws):
    """:class:`shared.Draws` that also takes any iterable to choose from,
    with any floats, arrays and optional keywords."""

    def choice(self, items):
        items = list(items)
        if self.draw is not None:
            return self.draw(st.sampled_from(items))
        return items[int(self.rng.integers(len(items)))]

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


#: :func:`shared.seeded_cases` with the draws above.
seeded_cases = partial(shared.seeded_cases, draws=Draws)


def with_arrays(call, *args, **kwargs):
    """``call(*args, **kwargs)`` and the arrays of its :func:`relocate_arrays`
    call (None without one), which it does not return."""
    return shared.spy_arrays(
        "seis.locate.growclust.core.relocate_arrays", call, *args, **kwargs
    )


def read_vzmodel(path, **options):
    """GrowClust's velocity model file, read by seis.io."""
    return sio.read_velocity_model(path, format="growclust.vzmodel", **options)
