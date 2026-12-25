"""A swarm of small earthquakes in continuous records."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from seis._patch import Patch, Spool
from seis.core.earth import LayeredModel
from seis.core.geo import gps2dist_azimuth
from seis.core.tables import EventTables
from seis.core.traveltime import _first_arrival
from seis.core.velocity import old_form
from seis.examples._synthetic import _ns, _timed, make_synthetic
from seis.inventory import Inventory

#: The scattered waves of a station, and how fast they die away (s).
_SCATTERED, _DECAY = 300, 3.0
#: The waves: a Ricker wavelet of this frequency (Hz), and the speed of those
#: scattered at the source (m/s).
_FREQUENCY, _SPEED = 5.0, 3000.0
_PAD = 30.0


@dataclass
class SwarmExample:
    """
    A swarm in continuous records, and the part of it that a catalog has
    (`make_swarm()`).

    Parameters
    ----------
    catalog : seis.core.EventTables
        The largest events, with picks, magnitudes and origins a few hundred
        metres from the true ones.
    inventory : seis.Inventory
        The stations (network ``XX``).
    model : LayeredModel
        The model of the first arrivals.
    waveforms : seis.Spool
        Records of all stations (m/s), a patch of three channels for each
        station and hour, unfiltered.
    truth : pandas.DataFrame
        All events, one row each: ``event_id``, ``time``, ``latitude``,
        ``longitude``, ``depth`` (m below sea level), ``magnitude`` and
        ``known``, whether the catalog has it.
    """

    catalog: EventTables
    inventory: Inventory
    model: LayeredModel
    waveforms: Spool
    truth: pd.DataFrame


def make_swarm(
    n_events: int = 8,
    n_hidden: int = 24,
    n_stations: int = 5,
    *,
    duration: float = 4 * 3600.0,
    radius: float = 150.0,
    noise_level: float = 1e-7,
    seed: int = 0,
) -> SwarmExample:
    """
    Make the records of a swarm of small earthquakes, most of them too small to
    be picked.

    All events have the same mechanism and lie within ``radius`` of each other.
    At a station each gives a P and an S wave, which start at the times of the
    model, and scattered waves behind them. These left the source in all
    directions, so each has its own change of delay with the place of the event:
    the farther two events are apart, the less they are alike. The records have
    40 samples per second, and the waves reach 15 Hz.

    Parameters
    ----------
    n_events : int, default 8
        The events of the catalog, of magnitudes from 1 on.
    n_hidden : int, default 24
        Smaller events, down to magnitude -0.5, that only ``truth`` has. Each
        magnitude unit has ten times as many as the next.
    n_stations : int, default 5
        The stations, 6 to 20 km from the swarm.
    duration : float, default 14400.0
        How long the records are (s).
    radius : float, default 150.0
        How far the events are from the middle of the swarm, one standard
        deviation along each axis (m).
    noise_level : float, default 1e-7
        The root mean square of the noise on each channel (m/s). It is white;
        at magnitude 0 and 10 km the S wave is about as large.
    seed : int, default 0
        Seed of the random generator.

    Returns
    -------
    SwarmExample
        The ``catalog``, ``inventory``, ``model``, ``waveforms`` and ``truth``.
    """
    rng = np.random.default_rng(seed)
    base = make_synthetic(1, n_stations, station_radius=20000.0, seed=seed)
    layers, lat0, lon0 = old_form(base.model), 40.0, -120.0
    start = np.datetime64("2024-05-01T00:00:00", "ns").astype(np.int64)
    n = n_events + n_hidden
    # Events apart from the ends of the records, in any order of size.
    time = np.sort(rng.uniform(_PAD, duration - 2 * _PAD, n))
    known = np.isin(np.arange(n), rng.choice(n, n_events, replace=False))
    # (Gutenberg and Richter's law with b = 1)
    small = -np.log10(1.0 - rng.uniform(size=n) * (1.0 - 10**-1.5)) - 0.5
    magnitude = np.where(known, 1.0 + rng.exponential(0.3, n), small)
    place = rng.normal(0.0, radius, (n, 3))
    m_lat = 111190.0  # metres per degree of latitude
    latitude = lat0 + place[:, 1] / m_lat
    longitude = lon0 + place[:, 0] / (m_lat * math.cos(math.radians(lat0)))
    depth = 8000.0 + place[:, 2]
    event_id = [f"smi:local/seis/examples/swarm/{e}" for e in range(n)]

    stations = base.inventory.stations
    sampling_rate = 40.0
    count = round(duration * sampling_rate)
    # (the samples that a wavelet reaches)
    reach = math.ceil(2.0 / _FREQUENCY * sampling_rate)
    near = np.arange(-reach, reach + 1)
    patches, picks = [], []
    for code, lat, lon in zip(
        stations["station"], stations["latitude"], stations["longitude"], strict=True
    ):
        data = rng.normal(0.0, noise_level, (3, count))
        distance = gps2dist_azimuth(lat, lon, latitude, longitude)[0]
        # The scattered waves: when they come after the P wave (a third of
        # them, before the S wave) or the S wave, how much earlier they are for
        # an event farther their way, and their amplitudes on each channel.
        after_p = np.arange(_SCATTERED) < _SCATTERED // 3
        delay = rng.uniform(0.0, 5 * _DECAY, _SCATTERED)
        way = rng.normal(size=(_SCATTERED, 3))
        way /= np.linalg.norm(way, axis=1, keepdims=True) * _SPEED
        size = rng.normal(size=(3, _SCATTERED)) * np.exp(-delay / _DECAY)
        size *= np.where(after_p, 0.1, 0.25)
        for e in range(n):
            tt = [
                _first_arrival(layers, depth[e], distance[e], phase)[0]
                for phase in ("P", "S")
            ]
            earlier = way @ place[e]
            late = np.concatenate([tt, np.where(after_p, *tt) + delay - earlier])
            first = int(time[e] * sampling_rate)
            # (a wavelet starts at its arrival, 1 / _FREQUENCY before its middle)
            late += time[e] - first / sampling_rate + 1.0 / _FREQUENCY
            amplitude = np.column_stack([[0.4, 0.1, 0.1], [0.3, 0.8, 0.8], size])
            at = (late * sampling_rate).astype(int)[:, None] + near
            arg = (np.pi * _FREQUENCY * (at / sampling_rate - late[:, None])) ** 2
            ricker = (1.0 - 2.0 * arg) * np.exp(-arg)
            scale = 7.2e-7 * 10 ** magnitude[e] * 1e4 / distance[e]
            for row, sizes in enumerate(amplitude):
                wave = np.bincount(at.ravel(), (sizes[:, None] * ricker).ravel())
                part = data[row, first : first + len(wave)]
                part += scale * wave[: len(part)]
            for phase, channel, t in zip(("P", "S"), ("HHZ", "HHN"), tt, strict=True):
                if known[e]:
                    picks.append(
                        {
                            "event_id": event_id[e],
                            "resource_id": f"{event_id[e]}/pick/{code}/{phase}",
                            "network": "XX",
                            "station": code,
                            "channel": channel,
                            "phase_hint": phase,
                            "time": start + _ns(time[e] + t + rng.normal(0.0, 0.03)),
                            "uncertainty": 0.03,
                        }
                    )
        hour = round(3600 * sampling_rate)
        patches += [
            Patch.from_timeseries(
                data[:, at : at + hour],
                start=np.datetime64(int(start + _ns(at / sampling_rate)), "ns"),
                step=1.0 / sampling_rate,
                units="m/s",
                channel=[f"XX.{code}..HH{c}" for c in "ZNE"],
            )
            for at in range(0, count, hour)
        ]
    truth = pd.DataFrame(
        {
            "event_id": event_id,
            "time": [start + _ns(t) for t in time],
            "latitude": latitude,
            "longitude": longitude,
            "depth": depth,
            "magnitude": magnitude,
            "known": known,
        }
    ).astype({"time": "datetime64[ns]"})
    rows = truth[known]
    off = rng.normal(0.0, 300.0, (len(rows), 3))
    origins = rows.drop(columns=["magnitude", "known"]).assign(
        resource_id=rows["event_id"] + "/origin",
        latitude=rows["latitude"] + off[:, 0] / m_lat,
        longitude=rows["longitude"] + off[:, 1] / m_lat,
        depth=rows["depth"] + off[:, 2],
        preferred=True,
    )
    magnitudes = pd.DataFrame(
        {
            "event_id": rows["event_id"],
            "resource_id": rows["event_id"] + "/magnitude",
            "magnitude": rows["magnitude"].round(1),
            "magnitude_type": "ML",
            "preferred": True,
        }
    )
    events = pd.DataFrame(
        {
            "event_id": rows["event_id"],
            "preferred_origin_id": origins["resource_id"],
            "preferred_magnitude_id": magnitudes["resource_id"],
        }
    )
    catalog = EventTables(
        events=events, origins=origins, magnitudes=magnitudes, picks=_timed(picks)
    )
    channels = base.inventory.channels.assign(sampling_rate=sampling_rate)
    inventory = Inventory.from_table(channels)
    return SwarmExample(catalog, inventory, base.model, Spool(patches), truth)
