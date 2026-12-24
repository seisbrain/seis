"""Synthetic traces with known onsets for the pick tests."""

from __future__ import annotations

import numpy as np
from obspy import Stream, Trace, UTCDateTime
from seis._seis import pick as _pick

T0 = UTCDateTime(2024, 1, 1)
RATE = 100.0


def of_one(function: str, x, *args, rate: float = RATE, **options):
    """What a function of the binding gives of one trace."""
    out = getattr(_pick, function)([x], np.array([rate]), *args, **options)
    return out[0] if function == "characteristic" else out


def polarity_at(x, index, uncertainty=None, rate=RATE, **options) -> dict:
    """The binding's polarities at samples ``index`` of one trace, or of row k
    of an array for the k-th."""
    data, index = np.atleast_2d(x), np.array(index, dtype=np.float64)
    rows = np.arange(len(index)) if len(data) > 1 else np.zeros(len(index), int)
    if uncertainty is not None:
        uncertainty = np.broadcast_to(np.float64(uncertainty), len(index)).copy()
    rates = np.full(len(data), rate)
    return _pick.polarity(data, rates, rows, index, uncertainty, **options)


def wavelet(n: int, at: int, amp: float, freq: float, rate: float = RATE):
    """A decaying sinusoid starting at sample ``at`` (zero before)."""
    out = np.zeros(n)
    t = np.arange(n - at) / rate
    out[at:] = amp * np.sin(2 * np.pi * freq * t) * np.exp(-t)
    return out


def onset_signal(seed: int, n: int = 6000, at: int = 3000, amp: float = 30.0):
    """Unit noise with a P-like arrival at sample ``at``."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=n) + wavelet(n, at, amp, 8.0)


def three_component(seed: int, n: int = 6000, p: int = 2500, s: int = 4000):
    """Vertical, north and east noise with a P arrival (mostly vertical) at
    ``p`` and an S arrival (mostly horizontal) at ``s``."""
    rng = np.random.default_rng(seed)
    z, north, east = (rng.normal(size=n) for _ in range(3))
    z += wavelet(n, p, 20, 8) + wavelet(n, s, 10, 4)
    north += wavelet(n, p, 4, 8) + wavelet(n, s, 60, 4)
    east += wavelet(n, p, 4, 8) + wavelet(n, s, 30, 4)
    return z, north, east


def trace(channel: str, data, *, station="A", rate=RATE, start=T0) -> Trace:
    header = dict(
        network="XX",
        station=station,
        location="",
        channel=channel,
        sampling_rate=rate,
        starttime=start,
    )
    data = data if isinstance(data, np.ndarray) else np.asarray(data)
    return Trace(data, header=header)


def station_stream(seed: int, station: str = "A", **kw) -> Stream:
    z, north, east = three_component(seed, **kw)
    return Stream(
        [
            trace("HHZ", z, station=station),
            trace("HHN", north, station=station),
            trace("HHE", east, station=station),
        ]
    )


def mechanism_waveforms(snr: float, seed: int = 0, freq: float = 6.0):
    """
    The ``"synthetic"`` example catalog (P polarities cleared) with a
    vertical trace per P pick: a decaying sinusoid from the pick on of amplitude
    ``snr`` times the P radiation of the true mechanism (signed: the first
    motion) plus unit noise. Returns ``(example, stream, truth)``, where
    ``truth`` maps (event position, station) to the true first motion
    (+1 or -1).
    """
    from shared import load

    from seis.core.geo import gps2dist_azimuth
    from seis.core.traveltime import first_arrival
    from seis.examples import radiation
    from seis.source import double_couple_tensor

    ex = load()
    tensor = double_couple_tensor(30.0, 60.0, 90.0, 1.0)
    stations = {s.code: s for net in ex.inventory for s in net}
    rng = np.random.default_rng(seed)
    traces, truth = [], {}
    for e, event in enumerate(ex.catalog):
        origin = ex.truth.iloc[e]
        for pick in event.picks:
            if pick.phase_hint != "P":
                continue
            sta = stations[pick.waveform_id.station_code]
            dist, az, _ = gps2dist_azimuth(
                origin.latitude, origin.longitude, sta.latitude, sta.longitude
            )
            _, takeoff = first_arrival(ex.model, origin.depth, dist, "P")
            amp, _ = radiation(tensor, az, takeoff)
            truth[(e, sta.code)] = 1 if amp > 0 else -1
            x = snr * amp * wavelet(2000, 999, 1.0, freq) + rng.normal(size=2000)
            traces.append(trace("HHZ", x, station=sta.code, start=pick.time - 10.0))
            pick.polarity = None
    return ex, Stream(traces), truth
