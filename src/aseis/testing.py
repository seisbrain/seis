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
from obspy import Catalog, Inventory, Stream, Trace, UTCDateTime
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
from aseis.core.velocity import check_layered_model, layered_model, velocity_at

#: A simple crustal model used by default (each dataset gets its own copy):
#: layer tops in m, velocities in m/s, Vp/Vs 1.75.
DEFAULT_MODEL = layered_model(
    [0.0, 4000.0, 15000.0, 30000.0],
    np.array([5000.0, 6000.0, 6600.0, 8000.0]),
    np.array([5000.0, 6000.0, 6600.0, 8000.0]) / 1.75,
    name="synth",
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
    station_radius: float = 40000.0,
    event_radius: float = 8000.0,
    depth_range: tuple[float, float] = (6000.0, 14000.0),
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
    catalog origins are the true locations shifted by a few kilometres, as a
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
    station_radius : float, default 40000.0
        Radius (m) of the station ring around ``center``.
    event_radius : float, default 8000.0
        Radius (m) of the event cluster around ``center``.
    depth_range : tuple of float, default (6000.0, 14000.0)
        Bounds of the event depths (m below sea level).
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
        ``depth`` (m below sea level)).
    """
    given = check_layered_model(DEFAULT_MODEL if model is None else model)
    model = layered_model(
        *(given[n].values.copy() for n in ("depth", "vp", "vs")),
        name=given.attrs["name"],
    )
    rng = np.random.default_rng(seed)
    start = start or UTCDateTime(2024, 5, 1, 12, 0, 0)
    lat0, lon0 = center
    m_lat = 111190.0  # metres per degree of latitude
    m_lon = m_lat * math.cos(math.radians(lat0))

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
        lat = lat0 + y / m_lat
        lon = wrap_longitude(lon0 + x / m_lon)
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
        lat = lat0 + r * math.cos(th) / m_lat
        lon = wrap_longitude(lon0 + r * math.sin(th) / m_lon)
        depth = float(rng.uniform(*depth_range))
        time = start + 3600 * e + float(rng.uniform(0, 60))
        event = Event(resource_id=ResourceIdentifier(f"smi:local/synthetic/event/{e}"))
        for sta in stations:
            dist_m, az, _ = gps2dist_azimuth(lat, lon, sta.latitude, sta.longitude)
            for phase, cha in (("P", "HHZ"), ("S", "HHE")):
                tt, takeoff = first_arrival(model, depth, dist_m, phase)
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
        shift = rng.normal(0, 2000.0, 2)
        start_origin = Origin(
            time=time + float(rng.normal(0, 0.3)),
            latitude=lat + shift[0] / m_lat,
            longitude=wrap_longitude(lon + shift[1] / m_lon),
            depth=depth + float(rng.normal(0, 2000.0)),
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
                depth=depth,
            )
        )
    return SyntheticDataset(catalog, inventory, model, pd.DataFrame(truth))


@dataclass
class SourceDataset:
    """Synthetic events with velocity records of Brune sources and the
    true source parameters (`make_source_dataset()`)."""

    catalog: Catalog
    inventory: Inventory
    model: xr.Dataset
    stream: Stream
    #: One row per event: event_id, mw, m0 (N·m), fc (Hz), t_star (s).
    truth: pd.DataFrame


def _pulse(n, rate, t0, omega0, fc, t_star):
    """Ground velocity (m/s) of a causal Brune displacement pulse with
    spectrum ``omega0 / (1 + (f/fc)^2) · exp(-π f t*)`` (m·s), starting
    at ``t0`` s after the first sample."""
    f = np.fft.rfftfreq(n, 1.0 / rate)
    disp = omega0 / (1 + 1j * f / fc) ** 2 * np.exp(-np.pi * f * t_star)
    vel = 2j * np.pi * f * disp * np.exp(-2j * np.pi * f * t0)
    return np.fft.irfft(vel * rate, n)


def make_source_dataset(
    n_events: int = 2,
    n_stations: int = 8,
    *,
    mw=3.0,
    fc=5.0,
    t_star: float = 0.02,
    density: float = 2500.0,
    noise: float = 1e-3,
    sampling_rate: float = 100.0,
    seed: int = 7,
) -> SourceDataset:
    """
    Make events with velocity records of Brune P and S pulses of known
    moment, corner frequency and t*.

    The catalog, stations and model are `make_synthetic_dataset()`'s.
    Every station has HHZ, HHN and HHE traces (m/s) from 20 s before to
    60 s after each origin: a P pulse on HHZ at the P pick and an S pulse
    split equally between HHN and HHE at the S pick, scaled for 1/r
    spreading, the average radiation pattern (0.52, 0.62), a free surface
    factor 2 and ``density`` with the model's velocities at the catalog
    origin and below the station, plus white noise.

    Parameters
    ----------
    n_events : int, default 2
        Number of events.
    n_stations : int, default 8
        Number of stations.
    mw : float or sequence of float, default 3.0
        Moment magnitude of every event, or of each.
    fc : float or sequence of float, default 5.0
        Corner frequency (Hz) of every event, or of each.
    t_star : float, default 0.02
        Attenuation t* (s) of every path.
    density : float, default 2500.0
        Density at the source and the stations (kg/m³).
    noise : float, default 1e-3
        Standard deviation of the white noise, relative to the largest
        velocity of each station's records.
    sampling_rate : float, default 100.0
        Sampling rate (Hz).
    seed : int, default 7
        Seed of the catalog and the noise.

    Returns
    -------
    SourceDataset
        The ``catalog``, ``inventory``, ``model``, ``stream`` and
        ``truth`` (one row per event: ``event_id``, ``mw``, ``m0`` in N·m,
        ``fc`` in Hz and ``t_star`` in s).

    Examples
    --------
    >>> from aseis import testing
    >>> data = testing.make_source_dataset(n_events=1, n_stations=4, mw=2.5)
    >>> len(data.stream), float(data.truth.mw[0])
    (12, 2.5)
    """
    from aseis._aseis import source as _src
    from aseis.core import tables as T
    from aseis.source import _catalog as C

    ds = make_synthetic_dataset(n_events=n_events, n_stations=n_stations, seed=seed)
    tables = T.to_tables(ds.catalog)
    refs = C.origins(tables)
    picks = C.station_picks(tables)
    n_ev = len(refs)
    mws = np.broadcast_to(np.asarray(mw, dtype=np.float64), (n_ev,))
    fcs = np.broadcast_to(np.asarray(fc, dtype=np.float64), (n_ev,))
    truth = pd.DataFrame(
        {
            "event_id": refs.index.to_numpy(dtype=object).astype(str),
            "mw": mws,
            "m0": _src.seismic_moment(np.ascontiguousarray(mws)),
            "fc": fcs,
            "t_star": t_star,
        }
    )
    rows = picks.assign(location="", channel="HHZ")
    geo = C.geometry(rows, refs, ds.inventory)
    rng = np.random.default_rng(seed)
    traces = []
    for k, pk in enumerate(rows.to_dict("records")):
        e = refs.index.get_loc(pk["event_id"])
        start = UTCDateTime(ns=int(geo.origin_ns[k])) - 20.0
        n = int(80 * sampling_rate)
        depth, elev = geo.depth[k : k + 1], -geo.elevation[k : k + 1]
        comps = {c: np.zeros(n) for c in "ZNE"}
        for phase, radiation, chans in (("P", 0.52, "Z"), ("S", 0.62, "NE")):
            when = pk["p_time"] if phase == "P" else pk["s_time"]
            v_src = velocity_at(ds.model, depth, phase)[0]
            v_sta = velocity_at(ds.model, elev, phase)[0]
            coeff = 4 * np.pi * density * v_src**2.5 * v_sta**0.5 / (2.0 * radiation)
            omega0 = truth.m0[e] / (coeff * geo.distance[k])
            t0 = (pd.Timestamp(when).value - start.ns) / C.NS
            pulse = _pulse(n, sampling_rate, t0, omega0, fcs[e], t_star)
            for c in chans:
                comps[c] += pulse / np.sqrt(len(chans))
        scale = noise * max(np.abs(comps["N"]).max(), np.abs(comps["Z"]).max())
        for c, x in comps.items():
            header = dict(
                network=pk["network"],
                station=pk["station"],
                channel=f"HH{c}",
                sampling_rate=sampling_rate,
                starttime=start,
            )
            traces.append(Trace(x + scale * rng.standard_normal(n), header=header))
    return SourceDataset(ds.catalog, ds.inventory, ds.model, Stream(traces), truth)


def _coda(t, freqs, amplitudes, phases, decay):
    """A coda at lags ``t`` (s): the sum of cosines of ``freqs`` (Hz) under
    an exponential envelope of time constant ``decay`` (s). Negative lags
    take ``phases[1]``, positive ones ``phases[0]`` (a correlation
    function's two sides)."""
    side = (t < 0).astype(int)
    arg = 2 * np.pi * np.abs(t)[:, None] * freqs[None, :]
    waves = np.cos(arg + np.take(phases, side, axis=0)) @ amplitudes
    return np.exp(-np.abs(t) / decay) * waves


def make_dvv_pair(
    dvv=0.004,
    *,
    sampling_rate: float = 20.0,
    duration: float = 80.0,
    freqmin: float = 0.5,
    freqmax: float = 2.0,
    noise: float = 0.0,
    correlation: bool = False,
    seed: int = 0,
) -> tuple[Trace, Stream]:
    """
    A reference waveform and current waveforms of known velocity changes,
    for the dv/v measurements of `aseis.waveform`.

    The reference is a band-limited coda: 200 cosines of random
    frequencies in ``freqmin``-``freqmax`` and random phases, under an
    exponential envelope decaying over ``duration / 3``. Current trace
    ``k`` is the reference with its lag axis stretched by ``dvv[k]``,
    ``current(t) = reference(t (1 + dvv[k]))`` (evaluated exactly, not
    interpolated), plus independent band-limited noise of ``noise`` times
    the reference's rms amplitude.

    Parameters
    ----------
    dvv : float or sequence of float, default 0.004
        The velocity change of each current trace (a fraction).
    sampling_rate : float, default 20.0
        Samples per second (Hz).
    duration : float, default 80.0
        The largest lag (s).
    freqmin, freqmax : float, default 0.5 and 2.0
        The band of the waveforms (Hz).
    noise : float, default 0.0
        The rms of the noise added to each current trace, relative to the
        reference's.
    correlation : bool, default False
        Make correlation functions of lags ``-duration..duration`` (zero
        lag at the middle sample, ``zero_lag="center"``; the two sides
        differ) instead of codas of lags ``0..duration`` (zero lag at the
        start).
    seed : int, default 0
        The random seed.

    Returns
    -------
    tuple of obspy.Trace and obspy.Stream
        The reference (``XX.DVV..HHZ``, starting 2020-01-01) and one current
        trace per value of ``dvv`` (the same id, starting a day apart).
    """
    from aseis.waveform import Stream as AseisStream
    from aseis.waveform import Trace as AseisTrace

    rng = np.random.default_rng(seed)
    values = np.atleast_1d(np.asarray(dvv, dtype=np.float64))
    n = round(duration * sampling_rate)
    lag = np.arange(-n if correlation else 0, n + 1) / sampling_rate

    def draw():
        return (
            rng.uniform(freqmin, freqmax, 200),
            rng.uniform(0.5, 1.0, 200),
            rng.uniform(0, 2 * np.pi, (2, 200)),
        )

    freqs, amplitudes, phases = draw()
    decay = duration / 3.0
    reference = _coda(lag, freqs, amplitudes, phases, decay)
    rms = np.sqrt(np.mean(reference**2))
    start = UTCDateTime(2020, 1, 1)
    header = {
        "network": "XX",
        "station": "DVV",
        "channel": "HHZ",
        "sampling_rate": sampling_rate,
    }
    current = []
    for k, change in enumerate(values):
        data = _coda(lag * (1.0 + change), freqs, amplitudes, phases, decay)
        if noise > 0:
            f, a, p = draw()
            extra = _coda(lag, f, a, p, np.inf)
            data = data + noise * rms * extra / np.sqrt(np.mean(extra**2))
        current.append(
            AseisTrace(data, header={**header, "starttime": start + 86400.0 * (k + 1)})
        )
    ref_trace = AseisTrace(reference, header={**header, "starttime": start})
    return ref_trace, AseisStream(current)


def epicentral_distance(lat1, lon1, lat2, lon2) -> float:
    """WGS84 distance in m between two points."""
    return gps2dist_azimuth(lat1, lon1, lat2, lon2)[0]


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
    "SourceDataset",
    "SyntheticDataset",
    "assert_runs_on_aseis_pool",
    "assert_strings_moved",
    "double_couple_tensor",
    "epicentral_distance",
    "kilometers2degrees",
    "make_dvv_pair",
    "make_source_dataset",
    "make_synthetic_dataset",
    "radiation",
    "thread_census",
]
