"""Synthetic inputs with known truth for the Octo tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis.core.proj import Projection

#: PyOcto's velocities (km/s), as `seis.associate.octo.compat` takes them.
VP, VS = 6.0, 3.5

#: Metres per km: `seis.associate.octo` and its binding are in m and m/s; the
#: helpers below make PyOcto's km.
KM = 1000.0
VP_M, VS_M = VP * KM, VS * KM

#: Settings small networks need (PyOcto's defaults ask for 3 P and 3 S
#: picks of 10).
SMALL = {
    "min_picks": 8,
    "min_p_picks": 4,
    "min_s_picks": 4,
}

#: The same for `seis.associate.octo.compat`, in PyOcto's names.
PYOCTO_SMALL = {name.replace("min_", "n_"): n for name, n in SMALL.items()}
PYOCTO_SMALL["n_p_and_s_picks"] = 3


def grid_stations(n: int = 5, spacing: float = 20.0, elevation: float = 0.0):
    """An ``n`` x ``n`` grid of PyOcto stations (id, x, y, z in km)."""
    xs, ys = np.meshgrid(np.arange(n) * spacing, np.arange(n) * spacing)
    return pd.DataFrame(
        {
            "id": [f"XX.S{i:03d}." for i in range(n * n)],
            "x": xs.ravel().astype(float),
            "y": ys.ravel().astype(float),
            "z": np.full(n * n, -elevation / 1000.0),
        }
    )


def synthetic_picks(
    stations: pd.DataFrame,
    n_events: int = 8,
    *,
    seed: int = 0,
    gap: float = 60.0,
    depth: tuple[float, float] = (2.0, 20.0),
    noise: float = 0.05,
    false_per_event: int = 5,
):
    """
    Events inside the network every ``gap`` s and their P and S picks at
    every station (straight rays at :data:`VP` and :data:`VS`, Gaussian
    noise), plus false picks at random stations and times. Returns
    ``(picks, events)``: picks (station, phase, time, event; -1 for false
    picks) in time order and the true events (time, x, y, z).
    """
    rng = np.random.default_rng(seed)
    lo = stations[["x", "y"]].min().to_numpy()
    hi = stations[["x", "y"]].max().to_numpy()
    ex = rng.uniform(lo[0] + 10, hi[0] - 10, n_events)
    ey = rng.uniform(lo[1] + 10, hi[1] - 10, n_events)
    ez = rng.uniform(*depth, n_events)
    et = 100.0 + gap * np.arange(n_events) + rng.uniform(0, gap / 4, n_events)
    rows = []
    for e in range(n_events):
        r = np.sqrt(
            (stations["x"] - ex[e]) ** 2
            + (stations["y"] - ey[e]) ** 2
            + (stations["z"] - ez[e]) ** 2
        ).to_numpy()
        for phase, v in (("P", VP), ("S", VS)):
            t = et[e] + r / v + rng.normal(0, noise, len(r))
            rows.append(
                pd.DataFrame(
                    {"station": stations["id"], "phase": phase, "time": t, "event": e}
                )
            )
    m = false_per_event * n_events
    rows.append(
        pd.DataFrame(
            {
                "station": rng.choice(stations["id"].to_numpy(), m),
                "phase": rng.choice(["P", "S"], m),
                "time": rng.uniform(0, et[-1] + gap, m),
                "event": -1,
            }
        )
    )
    picks = pd.concat(rows, ignore_index=True).sort_values("time", ignore_index=True)
    events = pd.DataFrame({"time": et, "x": ex, "y": ey, "z": ez})
    return picks, events


def limits(stations: pd.DataFrame, pad: float = 20.0, zlim=(0.0, 40.0)) -> dict:
    """The search volume around ``stations``, with time_before, in
    PyOcto's names."""
    return {
        "xlim": (stations["x"].min() - pad, stations["x"].max() + pad),
        "ylim": (stations["y"].min() - pad, stations["y"].max() + pad),
        "zlim": zlim,
        "time_before": 60.0,
    }


def in_metres(frame: pd.DataFrame) -> pd.DataFrame:
    """Stations or events of these helpers (x, y, z in km) in m, for the
    native API: x, y and depth."""
    out = frame.assign(**{c: frame[c] * KM for c in "xyz" if c in frame})
    return out.rename(columns={"z": "depth"})


def limits_m(
    stations: pd.DataFrame, pad: float = 20000.0, depth_range=(0.0, 40000.0)
) -> dict:
    """`limits()` of stations in m (pad and depth_range in m), in seis's
    names."""
    out = limits(stations, pad, depth_range)
    out["depth_range"] = out.pop("zlim")
    return out


def geographic(picks: pd.DataFrame, stations: pd.DataFrame):
    """The picks and stations of these helpers (in km, station by ``NET.STA.``)
    as a pick table and a station table about 40.5 degrees north, with their
    projection. Time 0 is 2013-04-11T05:00:00."""
    projection = Projection.from_proj("tmerc", "WGS84", 40.5, -112.1)
    lat, lon = projection.to_latlon(stations["x"] * KM, stations["y"] * KM)
    channels = pd.DataFrame(
        {
            "network": "XX",
            "station": stations["id"].str.split(".").str[1],
            "location": "",
            "channel": "HHZ",
            "latitude": lat,
            "longitude": lon,
            "elevation": -stations["z"] * KM,
            "depth": 0.0,
        }
    )
    start = pd.Timestamp("2013-04-11T05:00:00")
    table = pd.DataFrame(
        {
            "network": "XX",
            "station": picks["station"].str.split(".").str[1],
            "location": "",
            "channel": "HHZ",
            "phase_hint": picks["phase"],
            "time": start + pd.to_timedelta(picks["time"], unit="s"),
        }
    )
    return table.reset_index(drop=True), channels, projection


def match(found: pd.DataFrame, truth: pd.DataFrame, tol: float = 2.0) -> np.ndarray:
    """For each true event, the row of ``found`` within ``tol`` s, or -1."""
    times = found["time"].to_numpy()
    out = np.full(len(truth), -1)
    for i, t in enumerate(truth["time"]):
        d = np.abs(times - t)
        if len(d) and d.min() < tol:
            out[i] = int(np.argmin(d))
    return out
