"""Synthetic example datasets with known truth."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from seis._patch import Patch, Spool
from seis.core._mechanism import tensor_from_planes
from seis.core.geo import gps2dist_azimuth, wrap_longitude
from seis.core.tables import EventTables
from seis.core.times import to_datetime64
from seis.core.traveltime import first_arrival
from seis.core.velocity import check_layered_model, layered_model, velocity_at
from seis.inventory import Inventory

#: A simple crustal model used by default (each dataset gets its own copy):
#: layer tops in m, velocities in m/s, Vp/Vs 1.75.
DEFAULT_MODEL = layered_model(
    [0.0, 4000.0, 15000.0, 30000.0],
    np.array([5000.0, 6000.0, 6600.0, 8000.0]),
    np.array([5000.0, 6000.0, 6600.0, 8000.0]) / 1.75,
    name="synth",
)


@dataclass
class SyntheticExample:
    """
    A synthetic catalog with exact picks and the true event parameters
    (`make_synthetic()`).

    Parameters
    ----------
    catalog : seis.core.EventTables
        Events with P and S picks (P with polarities) and starting origins
        a few kilometres from the true locations.
    inventory : seis.Inventory
        The stations (network ``XX``).
    model : xarray.Dataset
        The 1D velocity model the picks were computed in.
    truth : pandas.DataFrame
        The true origins, one row per event: ``event_id``, ``time``,
        ``latitude``, ``longitude`` and ``depth`` (m below sea level).
    """

    catalog: EventTables
    inventory: Inventory
    model: xr.Dataset
    truth: pd.DataFrame


def double_couple_tensor(strike: float, dip: float, rake: float) -> np.ndarray:
    """
    Moment tensor of a double couple of unit seismic moment.

    Parameters
    ----------
    strike, dip, rake : float
        The fault plane (degrees, Aki & Richards' convention).

    Returns
    -------
    numpy.ndarray
        The 6 elements ``(m_rr, m_tt, m_pp, m_rt, m_rp, m_tp)`` (N·m, for a
        seismic moment of 1 N·m), r up, t south, p east: the order of
        QuakeML's ``Tensor`` and of `seis.greens.source()`.

    Examples
    --------
    ```python
    from seis import examples, greens

    tensor = 1e15 * examples.double_couple_tensor(30.0, 60.0, 90.0)
    src = greens.source(35.0, -117.0, 8000.0, "2020-01-01", moment_tensor=tensor)
    ```
    """
    return tensor_from_planes(strike, dip, rake, 1.0)


def radiation(tensor, azimuth: float, takeoff: float) -> tuple[float, float]:
    """
    P and S radiation amplitudes of a moment tensor along a ray.

    Parameters
    ----------
    tensor : array_like, shape (6,)
        The moment tensor ``(m_rr, m_tt, m_pp, m_rt, m_rp, m_tp)`` (N·m), r
        up, t south, p east (`double_couple_tensor()`).
    azimuth : float
        Ray azimuth (degrees clockwise from north).
    takeoff : float
        QuakeML takeoff angle (degrees from the downward vertical).

    Returns
    -------
    tuple of float
        The P amplitude (signed, positive is compression) and the S
        amplitude, in the tensor's unit (N·m; 1 for a unit tensor).

    Raises
    ------
    ValueError
        If ``tensor`` is not of shape (6,).
    """
    m = np.asarray(tensor, dtype=np.float64)
    if m.shape != (6,):
        raise ValueError(
            "tensor: needs shape (6,), (m_rr, m_tt, m_pp, m_rt, m_rp, m_tp), "
            f"not {m.shape}"
        )
    matrix = m[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]  # rows and columns r, t, p
    i, a = math.radians(takeoff), math.radians(azimuth)
    # r up, t south, p east
    ray = np.array(
        [-math.cos(i), -math.sin(i) * math.cos(a), math.sin(i) * math.sin(a)]
    )
    traction = matrix @ ray
    p_amp = float(ray @ traction)
    s_amp = float(np.linalg.norm(traction - p_amp * ray))
    return p_amp, s_amp


def make_synthetic(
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
    start="2024-05-01T12:00:00",
) -> SyntheticExample:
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
    start : time, default "2024-05-01T12:00:00"
        Time of the first hour of events (UTC).

    Returns
    -------
    SyntheticExample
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
    (first,) = to_datetime64([start])
    if np.isnat(first):
        raise ValueError("start: must be a time")
    start_ns = int(first.astype(np.int64))
    if n_events < 1:
        raise ValueError(f"n_events: must be at least 1, got {n_events}")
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
    channels = pd.DataFrame(
        {
            "network": "XX",
            "station": [f"S{k:03d}" for k in range(len(xs))],
            "latitude": lat0 + np.array(ys) / m_lat,
            "longitude": wrap_longitude(lon0 + np.array(xs) / m_lon),
            "elevation": 0.0,
            "depth": 0.0,
            "sampling_rate": 100.0,
        }
    )
    codes = {
        "channel": ["HHZ", "HHN", "HHE"],
        "azimuth": [0, 0, 90],
        "dip": [-90, 0, 0],
    }
    inventory = Inventory.from_table(channels.merge(pd.DataFrame(codes), how="cross"))

    tensor = double_couple_tensor(*mechanism)
    events, origins, picks, truth = [], [], [], []
    for e in range(n_events):
        event_id = f"smi:local/seis/examples/event/{e}"
        r = event_radius * math.sqrt(rng.uniform())
        th = rng.uniform(0, 2 * math.pi)
        lat = lat0 + r * math.cos(th) / m_lat
        lon = wrap_longitude(lon0 + r * math.sin(th) / m_lon)
        depth = float(rng.uniform(*depth_range))
        time = start_ns + _ns(3600 * e) + _ns(rng.uniform(0, 60))
        away = gps2dist_azimuth(lat, lon, channels["latitude"], channels["longitude"])
        for station, dist_m, az in zip(channels["station"], *away[:2], strict=True):
            for phase, channel in (("P", "HHZ"), ("S", "HHE")):
                tt, takeoff = first_arrival(model, depth, dist_m, phase)
                noise = rng.normal(0, pick_noise) if pick_noise else 0.0
                p_amp, _ = radiation(tensor, az, takeoff)
                sign = "positive" if p_amp > 0 else "negative"
                picks.append(
                    {
                        "event_id": event_id,
                        "resource_id": event_id + f"/pick/{station}/{phase}",
                        "station": station,
                        "channel": channel,
                        "phase_hint": phase,
                        "time": time + _ns(tt) + _ns(noise),
                        "polarity": sign if phase == "P" else "",
                    }
                )
        # A perturbed starting origin, as from a coarse catalog.
        shift = rng.normal(0, 2000.0, 2)
        origins.append(
            {
                "event_id": event_id,
                "resource_id": event_id + "/origin",
                "time": time + _ns(rng.normal(0, 0.3)),
                "latitude": lat + shift[0] / m_lat,
                "longitude": wrap_longitude(lon + shift[1] / m_lon),
                "depth": depth + float(rng.normal(0, 2000.0)),
            }
        )
        events.append(
            {"event_id": event_id, "preferred_origin_id": event_id + "/origin"}
        )
        place = {"latitude": lat, "longitude": lon, "depth": depth}
        truth.append({"event_id": event_id, "time": time, **place})
    catalog = EventTables(
        events=pd.DataFrame(events),
        origins=_timed(origins).assign(preferred=True),
        picks=_timed(picks).assign(
            network="XX", uncertainty=0.02, onset="impulsive", evaluation_mode="manual"
        ),
    )
    return SyntheticExample(catalog, inventory, model, _timed(truth))


def _ns(seconds) -> int:
    return round(float(seconds) * 1e9)


def _timed(rows: list[dict]) -> pd.DataFrame:
    """The rows as a table, their ``time`` (ns since 1970) as datetime64."""
    return pd.DataFrame(rows).astype({"time": "datetime64[ns]"})


@dataclass
class SourceExample:
    """
    Synthetic events with velocity records of Brune sources and the true
    source parameters (`make_source()`).

    Parameters
    ----------
    catalog : seis.core.EventTables
        The events, with P and S picks, as `make_synthetic()` makes them.
    inventory : seis.Inventory
        The stations, with HHZ, HHN and HHE channels.
    model : xarray.Dataset
        The 1D velocity model.
    waveforms : seis.Spool
        Velocity records (m/s): a patch of three channels for every event at
        every station.
    truth : pandas.DataFrame
        One row per event: ``event_id``, ``mw``, ``m0`` (N·m), ``fc`` (Hz)
        and ``t_star`` (s).
    """

    catalog: EventTables
    inventory: Inventory
    model: xr.Dataset
    waveforms: Spool
    truth: pd.DataFrame


def _pulse(n, rate, t0, omega0, fc, t_star):
    """Ground velocity (m/s) of a causal Brune displacement pulse with
    spectrum ``omega0 / (1 + (f/fc)^2) · exp(-π f t*)`` (m·s), starting
    at ``t0`` s after the first sample."""
    f = np.fft.rfftfreq(n, 1.0 / rate)
    disp = omega0 / (1 + 1j * f / fc) ** 2 * np.exp(-np.pi * f * t_star)
    vel = 2j * np.pi * f * disp * np.exp(-2j * np.pi * f * t0)
    return np.fft.irfft(vel * rate, n)


def make_source(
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
) -> SourceExample:
    """
    Make events with velocity records of Brune P and S pulses of known
    moment, corner frequency and t*.

    The catalog, stations and model are `make_synthetic()`'s.
    Every station has a patch of HHZ, HHN and HHE (m/s) from 20 s before to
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
    SourceExample
        The ``catalog``, ``inventory``, ``model``, ``waveforms`` and
        ``truth`` (one row per event: ``event_id``, ``mw``, ``m0`` in N·m,
        ``fc`` in Hz and ``t_star`` in s).

    Examples
    --------
    >>> from seis import examples
    >>> data = examples.make_source(n_events=1, n_stations=4, mw=2.5)
    >>> len(data.waveforms), float(data.truth.mw[0])
    (4, 2.5)
    """
    from seis._seis import source as _src
    from seis.source import _catalog as C

    ds = make_synthetic(n_events=n_events, n_stations=n_stations, seed=seed)
    refs = C.origins(ds.catalog)
    picks = C.station_picks(ds.catalog)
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
    patches = []
    for k, pk in enumerate(rows.to_dict("records")):
        e = refs.index.get_loc(pk["event_id"])
        start = int(geo.origin_ns[k]) - 20 * C.NS
        n = int(80 * sampling_rate)
        depth, elev = geo.depth[k : k + 1], -geo.elevation[k : k + 1]
        comps = {c: np.zeros(n) for c in "ZNE"}
        for phase, radiation, chans in (("P", 0.52, "Z"), ("S", 0.62, "NE")):
            when = pk["p_time"] if phase == "P" else pk["s_time"]
            v_src = velocity_at(ds.model, depth, phase)[0]
            v_sta = velocity_at(ds.model, elev, phase)[0]
            coeff = 4 * np.pi * density * v_src**2.5 * v_sta**0.5 / (2.0 * radiation)
            omega0 = truth.m0[e] / (coeff * geo.distance[k])
            t0 = (pd.Timestamp(when).value - start) / C.NS
            pulse = _pulse(n, sampling_rate, t0, omega0, fcs[e], t_star)
            for c in chans:
                comps[c] += pulse / np.sqrt(len(chans))
        scale = noise * max(np.abs(comps["N"]).max(), np.abs(comps["Z"]).max())
        records = np.stack(list(comps.values()))
        records += scale * rng.standard_normal(records.shape)
        patches.append(
            Patch.from_timeseries(
                records,
                start=np.datetime64(start, "ns"),
                step=1.0 / sampling_rate,
                units="m/s",
                channel=[f"{pk['network']}.{pk['station']}..HH{c}" for c in comps],
            ).update_attrs(data_type="velocity")
        )
    return SourceExample(ds.catalog, ds.inventory, ds.model, Spool(patches), truth)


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
) -> tuple[Patch, Spool]:
    """
    A reference waveform and current waveforms of known velocity changes,
    for the dv/v measurements of `seis.waveform`.

    The reference is a band-limited coda: 200 cosines of random
    frequencies in ``freqmin``-``freqmax`` and random phases, under an
    exponential envelope decaying over ``duration / 3``. Current waveform
    ``k`` is the reference with its lag axis stretched by ``dvv[k]``,
    ``current(t) = reference(t (1 + dvv[k]))`` (evaluated exactly, not
    interpolated), plus independent band-limited noise of ``noise`` times
    the reference's rms amplitude.

    Parameters
    ----------
    dvv : float or sequence of float, default 0.004
        The velocity change of each current waveform (a fraction; positive
        for faster, its waves arriving earlier).
    sampling_rate : float, default 20.0
        Samples per second (Hz).
    duration : float, default 80.0
        The largest lag (s).
    freqmin, freqmax : float, default 0.5 and 2.0
        The band of the waveforms (Hz).
    noise : float, default 0.0
        The rms of the noise added to each current waveform, relative to
        the reference's.
    correlation : bool, default False
        Make correlation functions of lags ``-duration..duration`` (zero
        lag at the middle sample, ``zero_lag="center"``; the two sides
        differ) instead of codas of lags ``0..duration`` (zero lag at the
        start).
    seed : int, default 0
        The random seed.

    Returns
    -------
    tuple of seis.Patch and seis.Spool
        The reference (one channel, ``XX.DVV..HHZ``, starting 2020-01-01) and
        one such patch per value of ``dvv``, each starting a day later.
    """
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

    def patch(data, day) -> Patch:
        start = np.datetime64("2020-01-01", "ns") + np.timedelta64(day, "D")
        step = 1.0 / sampling_rate
        return Patch.from_timeseries(
            data, start=start, step=step, channel="XX.DVV..HHZ"
        )

    current = []
    for k, change in enumerate(values):
        data = _coda(lag * (1.0 + change), freqs, amplitudes, phases, decay)
        if noise > 0:
            f, a, p = draw()
            extra = _coda(lag, f, a, p, np.inf)
            data = data + noise * rms * extra / np.sqrt(np.mean(extra**2))
        current.append(patch(data, k + 1))
    return patch(reference, 0), Spool(current)


__all__ = [
    "DEFAULT_MODEL",
    "SourceExample",
    "SyntheticExample",
    "double_couple_tensor",
    "make_dvv_pair",
    "make_source",
    "make_synthetic",
    "radiation",
]
