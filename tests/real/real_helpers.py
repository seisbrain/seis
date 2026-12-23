"""Synthetic stations and picks for the REAL tests, with known events."""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Velocities of the synthetic medium (m/s).
VP, VS = 6000.0, 3500.0

#: m of a degree of arc (REAL's).
M_PER_DEGREE = 111_190.0

#: Settings for small, fast runs.
FAST = {"sanum": 200, "search_radius": 15_000.0, "horizontal_spacing": 2_500.0}

#: A radius for the stations of `make_synthetic()`, some 20 km apart.
WIDE = {"search_radius": 35_000.0}


def stations(n: int = 5, spacing: float = 0.1, center=(42.0, 13.0)) -> pd.DataFrame:
    """An ``n`` by ``n`` grid of stations (degrees, elevation 0 m)."""
    lat, lon = np.meshgrid(
        center[0] + spacing * (np.arange(n) - (n - 1) / 2),
        center[1] + spacing * (np.arange(n) - (n - 1) / 2),
        indexing="ij",
    )
    k = n * n
    return pd.DataFrame(
        {
            "id": [f"XX.S{i:02d}." for i in range(k)],
            "network": ["XX"] * k,
            "code": [f"S{i:02d}" for i in range(k)],
            "latitude": lat.ravel(),
            "longitude": lon.ravel(),
            "elevation": np.zeros(k),
        }
    )


def arc(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle arc (degrees) on a sphere."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(
        np.radians(lon2 - lon1)
    )
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def picks(
    st: pd.DataFrame,
    n_events: int = 6,
    *,
    gap: float = 30.0,
    seed: int = 1,
    false_picks: int = 0,
    noise: float = 0.0,
    start: float = 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """P and S picks of ``n_events`` events ``gap`` s apart within the
    network (times in s), and the events."""
    rng = np.random.default_rng(seed)
    lat0, lon0 = st["latitude"].mean(), st["longitude"].mean()
    half = 0.3 * (st["latitude"].max() - st["latitude"].min())
    ev = pd.DataFrame(
        {
            "time": start + gap * np.arange(n_events),
            "latitude": lat0 + rng.uniform(-half, half, n_events),
            "longitude": lon0 + rng.uniform(-half, half, n_events),
            "depth": rng.uniform(3_000.0, 12_000.0, n_events),
        }
    )
    rows = []
    for _, e in ev.iterrows():
        d = arc(e.latitude, e.longitude, st["latitude"], st["longitude"]) * M_PER_DEGREE
        r = np.hypot(d, e.depth)
        for phase, v in (("P", VP), ("S", VS)):
            t = e.time + r / v + rng.normal(0.0, noise, len(st)) * (noise > 0)
            rows.append(pd.DataFrame({"station": st["id"], "phase": phase, "time": t}))
    if false_picks:
        t_end = start + gap * n_events
        rows.append(
            pd.DataFrame(
                {
                    "station": rng.choice(st["id"], false_picks),
                    "phase": rng.choice(["P", "S"], false_picks),
                    "time": rng.uniform(start, t_end, false_picks),
                }
            )
        )
    out = pd.concat(rows, ignore_index=True).sort_values("time", ignore_index=True)
    return out, ev


def arrays(st: pd.DataFrame, pk: pd.DataFrame) -> dict:
    """The arrays of `seis._seis.real.associate`."""
    ids = {s: i for i, s in enumerate(st["id"])}
    return {
        "station_latitude": st["latitude"].to_numpy(np.float64),
        "station_longitude": st["longitude"].to_numpy(np.float64),
        "station_elevation": st["elevation"].to_numpy(np.float64),
        "pick_time": pk["time"].to_numpy(np.float64),
        "pick_station": pk["station"].map(ids).to_numpy(np.int64),
        "pick_phase": (pk["phase"] == "S").to_numpy(np.int64),
    }
