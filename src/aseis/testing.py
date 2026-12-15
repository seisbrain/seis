"""Synthetic datasets for testing and trying out the program interfaces."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from obspy import Catalog, Inventory, UTCDateTime
from obspy.core.event import (
    Event,
    Origin,
    Pick,
    QuantityError,
    ResourceIdentifier,
    WaveformStreamID,
)
from obspy.core.inventory import Channel, Network, Station
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

from aseis.core._keys import id_string
from aseis.core.geo import wrap_longitude
from aseis.core.traveltime import first_arrival
from aseis.core.velocity import (
    check_layered_model,
    layered_model,
    layered_model_from_vp_vs,
)

#: A simple crustal model used by default (each dataset gets its own copy).
DEFAULT_MODEL = layered_model_from_vp_vs(
    depth=[0.0, 4.0, 15.0, 30.0], vp=[5.0, 6.0, 6.6, 8.0], vp_vs=1.75, name="synth"
)


@dataclass
class SyntheticDataset:
    """A synthetic catalog with exact picks and the true event parameters."""

    catalog: Catalog
    inventory: Inventory
    model: xr.Dataset
    truth: pd.DataFrame


def double_couple_tensor(strike: float, dip: float, rake: float) -> np.ndarray:
    """Moment tensor (north, east, down) of a unit double couple (Aki & Richards)."""
    s, d, r = (math.radians(x) for x in (strike, dip, rake))
    mxx = -(
        math.sin(d) * math.cos(r) * math.sin(2 * s)
        + math.sin(2 * d) * math.sin(r) * math.sin(s) ** 2
    )
    mxy = math.sin(d) * math.cos(r) * math.cos(2 * s) + 0.5 * math.sin(
        2 * d
    ) * math.sin(r) * math.sin(2 * s)
    mxz = -(
        math.cos(d) * math.cos(r) * math.cos(s)
        + math.cos(2 * d) * math.sin(r) * math.sin(s)
    )
    myy = (
        math.sin(d) * math.cos(r) * math.sin(2 * s)
        - math.sin(2 * d) * math.sin(r) * math.cos(s) ** 2
    )
    myz = -(
        math.cos(d) * math.cos(r) * math.sin(s)
        - math.cos(2 * d) * math.sin(r) * math.cos(s)
    )
    mzz = math.sin(2 * d) * math.sin(r)
    return np.array([[mxx, mxy, mxz], [mxy, myy, myz], [mxz, myz, mzz]])


def radiation(
    tensor: np.ndarray, azimuth: float, takeoff: float
) -> tuple[float, float]:
    """
    Return the P amplitude (signed, positive is compression) and S amplitude
    of a moment tensor for a ray with the given azimuth and QuakeML takeoff
    angle (degrees from the downward vertical).
    """
    i, a = math.radians(takeoff), math.radians(azimuth)
    ray = np.array([math.sin(i) * math.cos(a), math.sin(i) * math.sin(a), math.cos(i)])
    traction = tensor @ ray
    p_amp = float(ray @ traction)
    s_amp = float(np.linalg.norm(traction - p_amp * ray))
    return p_amp, s_amp


def make_synthetic_dataset(
    n_events: int = 6,
    n_stations: int = 16,
    model: xr.Dataset | None = None,
    center: tuple[float, float] = (40.0, -120.0),
    station_radius: float = 40.0,
    event_radius: float = 8.0,
    depth_range: tuple[float, float] = (6.0, 14.0),
    mechanism: tuple[float, float, float] = (30.0, 60.0, 90.0),
    pick_noise: float = 0.0,
    seed: int = 42,
    start: UTCDateTime | None = None,
) -> SyntheticDataset:
    """
    Make events, stations and exact first-arrival picks in a layered model.

    Stations sit at sea level (elevation 0) on a jittered ring and an inner
    cluster. Every event has a P pick on HHZ (with the polarity of the given
    double-couple mechanism) and an S pick on HHE at each station. The
    catalog origins are the true locations shifted by a few km, as a
    starting catalog would be; ``truth`` has the exact parameters.

    Parameters
    ----------
    n_events : int, default 6
        Number of events, one per hour from ``start``.
    n_stations : int, default 16
        Number of stations (network ``XX``).
    model : xarray.Dataset, optional
        Layered velocity model (default `DEFAULT_MODEL`). It is copied: each
        dataset's ``model`` is its own, with its own arrays, so changing it
        changes neither the model given nor any other dataset.
    center : tuple of float, default (40.0, -120.0)
        Latitude and longitude (degrees) of the center of the station ring and
        of the event cluster.
    station_radius : float, default 40.0
        Radius (km) of the station ring around ``center``.
    event_radius : float, default 8.0
        Radius (km) of the event cluster around ``center``.
    depth_range : tuple of float, default (6.0, 14.0)
        Bounds of the event depths (km below sea level).
    mechanism : tuple of float, default (30.0, 60.0, 90.0)
        Strike, dip and rake (degrees) of the double-couple mechanism that
        gives the P polarities.
    pick_noise : float, default 0.0
        Standard deviation (s) of Gaussian noise added to the pick times;
        0 gives exact picks.
    seed : int, default 42
        Seed of the random generator.
    start : obspy.UTCDateTime, optional
        Time of the first hour of events (default 2024-05-01T12:00:00).

    Returns
    -------
    SyntheticDataset
        The ``catalog``, ``inventory``, ``model`` and ``truth`` (one row per
        event: ``event_id``, ``time``, ``latitude``, ``longitude`` and
        ``depth_km``).
    """
    given = check_layered_model(DEFAULT_MODEL if model is None else model)
    model = layered_model(
        *(given[n].values.copy() for n in ("depth", "vp", "vs")),
        name=given.attrs["name"],
    )
    rng = np.random.default_rng(seed)
    start = start or UTCDateTime(2024, 5, 1, 12, 0, 0)
    lat0, lon0 = center
    km_lat = 111.19
    km_lon = 111.19 * math.cos(math.radians(lat0))

    # Stations: an outer ring and a few closer ones.
    n_inner = max(n_stations // 4, 1)
    angles = np.linspace(0, 360, n_stations - n_inner, endpoint=False)
    radii = station_radius * rng.uniform(0.6, 1.0, len(angles))
    xs = list(radii * np.sin(np.radians(angles)))
    ys = list(radii * np.cos(np.radians(angles)))
    xs += list(rng.uniform(-0.3, 0.3, n_inner) * station_radius)
    ys += list(rng.uniform(-0.3, 0.3, n_inner) * station_radius)
    stations = []
    for k, (x, y) in enumerate(zip(xs, ys, strict=True)):
        lat = lat0 + y / km_lat
        lon = wrap_longitude(lon0 + x / km_lon)
        channels = [
            Channel(
                code, "", lat, lon, 0.0, 0.0, azimuth=az, dip=dip, sample_rate=100.0
            )
            for code, az, dip in (("HHZ", 0, -90), ("HHN", 0, 0), ("HHE", 90, 0))
        ]
        stations.append(Station(f"S{k:03d}", lat, lon, 0.0, channels=channels))
    inventory = Inventory(networks=[Network("XX", stations=stations)], source="aseis")

    tensor = double_couple_tensor(*mechanism)
    catalog, truth = Catalog(), []
    for e in range(n_events):
        r = event_radius * math.sqrt(rng.uniform())
        th = rng.uniform(0, 2 * math.pi)
        lat = lat0 + r * math.cos(th) / km_lat
        lon = wrap_longitude(lon0 + r * math.sin(th) / km_lon)
        depth = float(rng.uniform(*depth_range))
        time = start + 3600 * e + float(rng.uniform(0, 60))
        event = Event(resource_id=ResourceIdentifier(f"smi:local/synthetic/event/{e}"))
        for sta in stations:
            dist_m, az, _ = gps2dist_azimuth(lat, lon, sta.latitude, sta.longitude)
            for phase, cha in (("P", "HHZ"), ("S", "HHE")):
                tt, takeoff = first_arrival(model, depth, dist_m / 1000.0, phase)
                noise = float(rng.normal(0, pick_noise)) if pick_noise else 0.0
                p_amp, _ = radiation(tensor, az, takeoff)
                event.picks.append(
                    Pick(
                        time=time + tt + noise,
                        waveform_id=WaveformStreamID("XX", sta.code, "", cha),
                        phase_hint=phase,
                        onset="impulsive",
                        polarity=(
                            ("positive" if p_amp > 0 else "negative")
                            if phase == "P"
                            else None
                        ),
                        time_errors=QuantityError(uncertainty=0.02),
                        evaluation_mode="manual",
                    )
                )
        # A perturbed starting origin, as from a coarse catalog.
        shift = rng.normal(0, 2.0, 2)
        start_origin = Origin(
            time=time + float(rng.normal(0, 0.3)),
            latitude=lat + shift[0] / km_lat,
            longitude=wrap_longitude(lon + shift[1] / km_lon),
            depth=(depth + float(rng.normal(0, 2.0))) * 1000.0,
        )
        event.origins.append(start_origin)
        event.preferred_origin_id = start_origin.resource_id
        catalog.append(event)
        truth.append(
            dict(
                event_id=id_string(event.resource_id),
                time=time,
                latitude=lat,
                longitude=lon,
                depth_km=depth,
            )
        )
    return SyntheticDataset(catalog, inventory, model, pd.DataFrame(truth))


def epicentral_distance_km(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in km between two points."""
    return gps2dist_azimuth(lat1, lon1, lat2, lon2)[0] / 1000.0


def assert_strings_moved(func, *args, **kwargs):
    """
    Call ``func(*args, **kwargs)`` (a binding returning a dict of columns,
    or one column) and assert that every text column of its result was
    moved, not copied: it is a pyarrow ``large_string`` array whose buffers
    were allocated by Rust (pyarrow's memory pool did not grow during the
    call, so pyarrow copied nothing), and ``pd.array(col, dtype="str")``
    wraps the same buffers. Numeric columns are checked as numpy moves
    (``owndata`` False, with a base). Returns the result.
    """
    import pyarrow as pa

    before = pa.total_allocated_bytes()
    result = func(*args, **kwargs)
    grown = pa.total_allocated_bytes() - before
    columns = result if isinstance(result, dict) else {"result": result}
    texts = 0
    for name, col in columns.items():
        if isinstance(col, pa.Array):
            assert col.type == pa.large_string(), f"{name}: {col.type}"
            # ArrowStringArray's private _pa_array; the stubs know only ExtensionArray
            wrapped = pd.array(col, dtype="str")._pa_array.chunk(0)  # ty: ignore[missing-attribute]
            same = [b.address for b in wrapped.buffers()[1:]]
            assert same == [b.address for b in col.buffers()[1:]], name
            texts += 1
        elif isinstance(col, np.ndarray):
            assert col.flags.owndata is False and col.base is not None, name
    assert texts, "the result has no text column"
    assert grown == 0, f"pyarrow allocated {grown} bytes: a text column was copied"
    return result


#: The names of the threads of aseis's rayon pool (``aseis-<i>``).
POOL_THREAD = re.compile(r"aseis-[0-9]+")


def thread_census() -> dict[str, int]:
    """
    Linux only: the threads of this process by kind, from
    ``/proc/self/task/*/comm``, the main thread not counted. ``"aseis"``:
    workers of aseis's rayon pool (``aseis-<i>``); ``"unnamed"``: threads
    with the process's own name, as rayon's global pool workers (which
    have no name) and threads of C libraries have; ``"named"``: the rest.
    """
    tasks = Path("/proc/self/task")
    if not tasks.is_dir():
        raise RuntimeError("thread_census needs Linux (/proc/self/task)")
    main = (tasks / str(os.getpid()) / "comm").read_text().strip()
    census = Counter({"aseis": 0, "unnamed": 0, "named": 0})
    for task in tasks.iterdir():
        if task.name == str(os.getpid()):
            continue
        try:
            name = (task / "comm").read_text().strip()
        except FileNotFoundError:  # (the thread ended meanwhile)
            continue
        if POOL_THREAD.fullmatch(name):
            census["aseis"] += 1
        else:
            census["unnamed" if name == main else "named"] += 1
    return dict(census)


_POOL_CHECK = """
import json, sys
from aseis.testing import thread_census
before = thread_census()
exec(compile(sys.argv[1], "<pool check>", "exec"), {"__name__": "__pool_check__"})
print(json.dumps([before, thread_census()]))
"""


def assert_runs_on_aseis_pool(
    code: str, *, threads: int = 2, env: dict | None = None, timeout: float = 300
) -> dict[str, int]:
    r"""
    Linux only: run ``code`` (Python source calling aseis) in a new Python
    process with ``RAYON_NUM_THREADS=threads`` and assert that its parallel
    work ran on aseis's pool, not rayon's global one: afterwards the
    process has ``threads`` ``aseis-<i>`` threads and no unnamed thread
    that was not there before ``code`` ran (rayon's global pool, built on
    first use in a new process, leaves its unnamed workers running).
    Returns the census after the call (`thread_census()`).

    A program test passes the calls of its entry points::

        from aseis import testing

        testing.assert_runs_on_aseis_pool(
            "import aseis.hash as ahash\n"
            "from aseis import testing\n"
            "d = testing.make_synthetic_dataset()\n"
            "ahash.focal_mechanisms(d.catalog, d.inventory, d.model)\n",
            threads=3,
        )

    ``_pool_threads()`` alone cannot show this: it builds aseis's pool
    itself, whatever the program's binding used.
    """
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",  # (no library threads to confuse)
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        **(env or {}),
        "RAYON_NUM_THREADS": str(threads),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _POOL_CHECK, code],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    before, after = json.loads(proc.stdout.strip().splitlines()[-1])
    new = after["unnamed"] - before["unnamed"]
    assert new == 0, (
        f"{new} unnamed thread(s) appeared: parallel work ran outside aseis's pool "
        "(use common::detach, not py.detach)"
    )
    assert after["aseis"] == threads, (
        f"{after['aseis']} aseis pool threads, not {threads}: the code ran no "
        "parallel work on aseis's pool"
    )
    return after


__all__ = [
    "DEFAULT_MODEL",
    "POOL_THREAD",
    "SyntheticDataset",
    "assert_runs_on_aseis_pool",
    "assert_strings_moved",
    "double_couple_tensor",
    "epicentral_distance_km",
    "kilometers2degrees",
    "make_synthetic_dataset",
    "radiation",
    "thread_census",
]
