"""Shared data of the seis.waveform tests."""

from __future__ import annotations

import numpy as np
import obspy
from seis._seis import xcorr as _xcorr
from shared import make_synthetic

RATE = 100.0


def wavelet(t, freq: float = 5.0) -> np.ndarray:
    """A Gabor wavelet of ``freq`` Hz centred at 0 (``t`` in seconds)."""
    t = np.asarray(t, dtype=np.float64)
    return np.exp(-((t * freq / 0.6) ** 2)) * np.cos(2 * np.pi * freq * t)


def shifted_pair(shift: float, *, noise=0.02, n=600, at=3.0, freq=5.0, seed=0):
    """Two traces at ``RATE`` with the wavelet at ``at`` and ``at + shift``
    seconds, plus independent noise of ``noise`` times the peak."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    a = wavelet(t - at, freq) + noise * rng.standard_normal(n)
    b = 0.7 * wavelet(t - at - shift, freq) + 0.7 * noise * rng.standard_normal(n)
    return a, b


def cluster(data, starts=None, **params) -> dict[str, np.ndarray]:
    """What the binding gives of traces at ``RATE``, starting together (s) if not said
    otherwise."""
    starts = np.zeros(len(data)) if starts is None else np.asarray(starts)
    return _xcorr.cluster(list(data), np.full(len(data), RATE), starts, **params)


def dataset_with_waveforms(
    *,
    n_events=5,
    n_stations=8,
    pick_noise=0.03,
    noise=0.05,
    seed=3,
    seconds=40.0,
    rates=None,
):
    """
    A synthetic catalog (`seis.examples.make_synthetic`) and event
    waveforms in which every arrival is a wavelet at its exact time (a P
    wavelet on HHZ, an S wavelet on HHN and HHE), with picks that are the
    exact arrivals plus Gaussian noise of ``pick_noise`` s (data noise
    ``noise`` times the wavelet peak), ``seconds`` long, sampled at ``RATE``
    or at ``rates[k]`` for event ``k``. Returns the
    noisy catalog, the stream, the exact catalog and the inventory.
    """
    data = make_synthetic(n_events=n_events, n_stations=n_stations, seed=seed)
    exact = data.catalog
    rng = np.random.default_rng(seed)
    st = obspy.Stream()
    for k, ev in enumerate(exact):
        origin = ev.preferred_origin() or ev.origins[-1]
        start = origin.time - 5.0
        rate = (rates or {}).get(k, RATE)
        n = int(seconds * rate)
        t = np.arange(n) / rate
        by_station: dict[str, dict] = {}
        for pick in ev.picks:
            arr = pick.time - start
            sta = pick.waveform_id.station_code
            by_station.setdefault(sta, {})[pick.phase_hint[0]] = arr
        for sta, arrivals in sorted(by_station.items()):
            for comp in "ZNE":
                phase = "P" if comp == "Z" else "S"
                x = noise * rng.standard_normal(n)
                if phase in arrivals:
                    x += wavelet(t - arrivals[phase], 5.0 if phase == "P" else 3.0)
                header = {
                    "network": "XX",
                    "station": sta,
                    "channel": f"HH{comp}",
                    "sampling_rate": rate,
                    "starttime": start,
                }
                st.append(obspy.Trace(x, header=header))
    noisy = exact.copy()
    for ev in noisy:
        for p in ev.picks:
            p.time += float(rng.normal(0.0, pick_noise))
    return noisy, st, exact, data.inventory
