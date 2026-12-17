"""Shared data and comparisons for the seis.waveform tests."""

from __future__ import annotations

import numpy as np
import obspy
from obspy import UTCDateTime

from seis import examples

DTYPES = ("float64", "float32", "int64", "int32", "int16")
LENGTHS = (1, 2, 3, 5, 17, 256, 1001)
T0 = UTCDateTime(2024, 5, 6, 7, 8, 9, 123456)


def walk(n: int, seed: int, dtype: str = "float64") -> np.ndarray:
    """A random walk with an offset and a trend, in ``dtype``."""
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(n)) + 50.0 + 0.01 * np.arange(n)
    if np.dtype(dtype).kind == "i":
        scale = 100.0 if dtype == "int16" else 1e5
        return np.round(x * scale).astype(dtype)
    return x.astype(dtype)


def trace(n: int, seed: int = 0, dtype: str = "float64", sr: float = 100.0, **stats):
    """An obspy.Trace of a random walk."""
    header = {
        "network": "XX",
        "station": f"S{seed % 7}",
        "channel": "HHZ",
        "sampling_rate": sr,
        "starttime": T0,
    }
    header.update(stats)
    return obspy.Trace(walk(n, seed, dtype), header=header)


def stream(n_traces: int = 4, n: int = 500, dtype: str = "float64", seed: int = 0):
    """An obspy.Stream of random walks with differing rates and lengths."""
    rates = (100.0, 40.0, 250.0, 20.0)
    return obspy.Stream(
        [
            trace(n + 13 * i, seed + i, dtype, sr=rates[i % 4], station=f"S{i}")
            for i in range(n_traces)
        ]
    )


def real_stream() -> obspy.Stream:
    """ObsPy's example stream (3 traces x 3000 samples, float64)."""
    return obspy.read()


def assert_same(
    ours, ref, rtol: float = 0.0, check_processing: bool = True, atol: float = 0.0
):
    """``ours`` (Trace or Stream) equals ObsPy's ``ref``: types, dtypes,
    masks, times and processing exactly; finite values within ``rtol``
    of the largest absolute reference value plus ``atol``; non-finite
    values in the same places."""
    if isinstance(ref, obspy.Stream):
        assert len(ours) == len(ref), (len(ours), len(ref))
        for a, b in zip(ours, ref, strict=True):
            assert_same(a, b, rtol, check_processing, atol)
        return
    assert isinstance(ours, obspy.Trace)
    assert ours.id == ref.id
    assert ours.stats.starttime.ns == ref.stats.starttime.ns
    assert ours.stats.npts == ref.stats.npts == len(ref.data)
    assert ours.stats.sampling_rate == ref.stats.sampling_rate
    if check_processing:
        assert ours.stats.get("processing") == ref.stats.get("processing")
    a, b = ours.data, ref.data
    assert isinstance(a, np.ma.MaskedArray) == isinstance(b, np.ma.MaskedArray), (
        type(a),
        type(b),
    )
    assert a.dtype == b.dtype, (a.dtype, b.dtype)
    if isinstance(b, np.ma.MaskedArray):
        np.testing.assert_array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))
        keep = ~np.ma.getmaskarray(b)
        a, b = np.ma.getdata(a)[keep], np.ma.getdata(b)[keep]
    if rtol == 0.0 and atol == 0.0:
        np.testing.assert_array_equal(a, b)
        return
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    np.testing.assert_array_equal(np.isnan(a64), np.isnan(b64))
    finite = np.isfinite(b64)
    np.testing.assert_array_equal(
        a64[~finite & ~np.isnan(b64)], b64[~finite & ~np.isnan(b64)]
    )
    if finite.any():
        err = np.abs(a64[finite] - b64[finite]).max()
        bound = rtol * np.abs(b64[finite]).max() + atol
        assert err <= bound, f"error {err:.3e} > {bound:.3e}"


F32_EPS = float(np.finfo(np.float32).eps)


def tolerance(obj, rtol: float = 0.0) -> dict:
    """``assert_same`` tolerances for processing ``obj``: ``rtol`` of the
    largest output and of the largest input sample (rounding errors scale
    with the input; a detrended output can be all rounding noise), plus
    for float32 data 8 float32 ulps of the largest input sample (ObsPy
    computes some steps in float32; seis computes in float64 and rounds
    the result once)."""
    traces = obj if isinstance(obj, obspy.Stream) else [obj]
    scale = max(
        (
            float(np.abs(tr.data.astype(np.float64)).max())
            for tr in traces
            if len(tr.data)
        ),
        default=0.0,
    )
    if any(tr.data.dtype == np.float32 for tr in traces):
        rtol = max(rtol, 8 * F32_EPS)
    return {"rtol": rtol, "atol": rtol * scale}


# Synthetic waveforms with known delays for the cross-correlation tests.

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
    data = examples.make_synthetic(n_events=n_events, n_stations=n_stations, seed=seed)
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
    noisy = exact.replace(
        events=[
            ev.replace(
                picks=[
                    p.replace(time=p.time + float(rng.normal(0.0, pick_noise)))
                    for p in ev.picks
                ]
            )
            for ev in exact
        ]
    )
    return noisy, st, exact, data.inventory
