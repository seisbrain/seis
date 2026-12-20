"""The methods of patches and spools against ObsPy's: equal numbers, or the
difference that the waveform guide names ("Coming from ObsPy")."""

from __future__ import annotations

import numpy as np
import obspy
import pytest
import scipy.signal as sig

import seis
from seis import pick
from seis import waveform as wf

T0 = obspy.UTCDateTime(2024, 1, 1, 0, 0, 0, 123456)

#: ObsPy's stream, and seis's own as long as there is one.
STREAMS = {"obspy": obspy.Stream.copy, "seis": wf.from_obspy}


def trace(n, rate=100.0, dtype="f8", channel="HHZ", start=0.0, seed=0):
    """A random walk with a trend and a line of 3 Hz, from ``start`` s after
    `T0` on."""
    rng = np.random.default_rng(seed + sum(channel.encode()))
    t = np.arange(n) / rate
    data = np.cumsum(rng.normal(size=n)) + 20 * np.sin(6 * np.pi * t) + 3 * t + 5
    header = {"network": "XX", "station": "A", "channel": channel}
    header |= {"sampling_rate": rate, "starttime": T0 + start}
    return obspy.Trace((10 * data).astype(dtype), header)


def three(n=3000, **options) -> obspy.Stream:
    return obspy.Stream([trace(n, channel=c, **options) for c in ("HHZ", "HHN", "HHE")])


RECORDS = {
    "example": obspy.read,
    "float32": lambda: three(dtype="f4"),
    "int32": lambda: three(dtype="i4"),
    "odd rate": lambda: three(2000, rate=33.3),
    "short": lambda: three(40),
}


def as_rows(waveforms, inner=0) -> np.ndarray:
    """The samples of each channel, without ``inner`` of them at each end."""
    stream = waveforms if isinstance(waveforms, obspy.Stream) else waveforms.to_obspy()
    rows = np.stack([tr.data for tr in stream])
    return rows[:, inner : rows.shape[1] - inner]


def close(found, expected, rtol):
    assert found.shape == expected.shape
    np.testing.assert_allclose(
        found, expected, rtol=0, atol=rtol * np.abs(expected).max()
    )


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("record", RECORDS)
@pytest.mark.parametrize(
    ("ours", "theirs", "inner"),
    [
        (lambda p: p.detrend("time"), ("detrend", "linear"), 0),
        (lambda p: p.demean("time"), ("detrend", "demean"), 0),
        (lambda p: p.detrend("time", "constant"), ("detrend", "constant"), 0),
        (lambda p: p.taper(time=0.05), ("taper", 0.05), 0),
        (lambda p: p.taper(time=(0.1, None)), ("taper", 0.1, "hann", None, "left"), 0),
        (lambda p: p.taper(time=(None, 0.2)), ("taper", 0.2, "hann", None, "right"), 0),
        # (second order at the two ends, ObsPy's first)
        (lambda p: p.differentiate("time"), ("differentiate",), 1),
        (lambda p: p.integrate("time"), ("integrate",), 0),
        (lambda p: p.normalize("time", norm="max"), ("normalize",), 0),
        (lambda p: p.decimate(None, time=4), ("decimate", 4, True), 0),
    ],
)
def test_equal_numbers(ours, theirs, inner, record, stream):
    records = RECORDS[record]()
    name, *args = theirs
    old = STREAMS[stream](records)
    old = getattr(old, name)(*args)  # (ObsPy's changes its own copy)
    single = records[0].data.dtype == "f4"
    found = ours(seis.Spool.from_obspy(records))
    close(as_rows(found, inner), as_rows(old, inner), 1e-6 if single else 1e-12)
    for patch, tr in zip(found, old, strict=True):
        assert patch.dtype == tr.data.dtype
        assert patch.to_obspy()[0].stats.starttime == tr.stats.starttime
        assert patch.tr.sampling_rate == tr.stats.sampling_rate


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("record", RECORDS)
@pytest.mark.parametrize(
    ("band", "theirs"),
    [
        ((1.0, 10.0), ("bandpass", {"freqmin": 1.0, "freqmax": 10.0})),
        ((None, 5.0), ("lowpass", {"freq": 5.0})),
        ((2.0, None), ("highpass", {"freq": 2.0})),
    ],
)
@pytest.mark.parametrize("corners", [1, 4, 7])
def test_causal_filters(band, theirs, corners, record, stream):
    """Equal; single samples stay single, where ObsPy's become double."""
    records = RECORDS[record]()
    kind, limits = theirs
    old = STREAMS[stream](records).filter(kind, corners=corners, **limits)
    spool = seis.Spool.from_obspy(records)
    found = spool.pass_filter(corners, zerophase=False, time=band)
    single = records[0].data.dtype == "f4"
    close(as_rows(found), as_rows(old), 1e-6 if single else 1e-10)
    assert found[0].dtype == ("f4" if single else "f8")


@pytest.mark.parametrize("stream", STREAMS)
def test_zero_phase_filters(stream):
    """The ends are padded, which ObsPy does not: equal away from them."""
    records = three(6000)
    band = {"freqmin": 2.0, "freqmax": 12.0, "zerophase": True}
    old = as_rows(STREAMS[stream](records).filter("bandpass", **band))
    found = as_rows(seis.Spool.from_obspy(records).pass_filter(time=(2.0, 12.0)))
    peak = np.abs(old).max()
    far = np.abs(found - old)[:, 300:-300]
    assert far.max() < 2e-5 * peak < np.abs(found - old).max()
    assert far[:, 1200:-1200].max() < 1e-12 * peak


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("n", [100, 101, 999, 1234])
def test_tapers(n, stream):
    """The same window, over one sample more where ObsPy rounds its length
    down, and where the length is given in seconds."""

    def window(samples):
        ramp = sig.windows.hann(2 * samples + 1)[:samples]
        return np.r_[ramp, np.ones(n - 2 * samples), ramp[::-1]]

    ones = obspy.Trace(np.ones(n), {"sampling_rate": 100.0})
    patch, old = seis.Patch.from_obspy(ones), STREAMS[stream](obspy.Stream([ones]))
    for share in (0.05, 0.17):
        theirs = old.copy().taper(share)[0].data
        np.testing.assert_allclose(theirs, window(int(share * n)), atol=1e-12)
        whole = share * n == round(share * n)
        np.testing.assert_allclose(
            patch.taper(time=share).data[0],
            window(int(share * n) + (not whole)),
            atol=1e-12,
        )
    theirs = old.copy().taper(None, max_length=0.25)[0].data
    np.testing.assert_allclose(theirs, window(25), atol=1e-12)
    ours = patch.taper(time=(0.25, "s")).data[0]
    np.testing.assert_allclose(ours, window(26), atol=1e-12)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("rate", [100.0, 20.0, 99.98, 1.0])
def test_windows_of_time(rate, stream):
    """The samples within the limits: ObsPy's without `nearest_sample`."""
    rng = np.random.default_rng(int(rate))
    for _ in range(40):
        n = int(rng.integers(2, 500))
        record = trace(n, rate, dtype="i4")
        start, end = (T0 + x / rate for x in np.sort(rng.uniform(-5, n + 5, 2)))
        old = STREAMS[stream](obspy.Stream([record]))
        old = old.trim(start, end, nearest_sample=False)
        patch = seis.Patch.from_obspy(record)
        new = patch.select(
            time=(np.datetime64(start.ns, "ns"), np.datetime64(end.ns, "ns"))
        )
        assert new.shape[1] == (len(old[0]) if old else 0)
        if new.size:
            (mine,) = new.to_obspy()
            np.testing.assert_array_equal(mine.data, old[0].data)
            assert mine.stats.starttime == old[0].stats.starttime


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("seed", range(20))
def test_joined_records(seed, stream):
    """Files that meet or overlap: `merge()` split at its gaps."""
    rng = np.random.default_rng(seed)
    cut = []
    for tr in three(3000, dtype=["i4", "f4"][seed % 2]):
        first = 0
        while first < 2500:
            last = first + int(rng.integers(50, 900))
            cut.append(tr.slice(T0 + first / 100, T0 + last / 100))
            first = last + int(rng.integers(-40, 30))
    cut = obspy.Stream([cut[k] for k in rng.permutation(len(cut))])
    old = STREAMS[stream](cut).merge(method=1).split()
    new = seis.Spool.from_obspy(cut).chunk(time=None).to_obspy()
    key = {"keys": ["channel", "starttime"]}
    new, old = new.sort(**key), old.sort(**key)
    assert len(new) == len(old)
    for a, b in zip(new, old, strict=True):
        assert a.id == b.id and a.stats.starttime == b.stats.starttime
        np.testing.assert_array_equal(a.data, b.data)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ({"station": "S0*"}, {"station": "S0*"}),
        ({"station": "S0[1-2]", "seed_channel": "*Z"}, {"id": "XX.S0[1-2]..??Z"}),
        ({"station": "S?1", "seed_channel": "HH[NE]"}, {"id": "*.S?1.*.HH[NE]"}),
        ({"network": "YY"}, {"network": "YY"}),
    ],
)
def test_codes(ours, theirs, stream):
    records = obspy.Stream()
    for station in ("S00", "S01", "S02", "S11"):
        for tr in three(20):
            tr.stats.station = station
            records += tr
    old = STREAMS[stream](records).select(**theirs)
    new = seis.Spool.from_obspy(records).select(**ours)
    assert [tr.id for tr in new.to_obspy()] == [tr.id for tr in old]


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize(
    ("method", "theirs", "params"),
    [
        ("recursive", "recstalta", {"sta": 0.5, "lta": 5.0}),
        ("classic", "classicstalta", {"sta": 0.5, "lta": 5.0}),
        ("z", "zdetect", {"sta": 1.0}),
    ],
)
def test_triggers(method, theirs, params, stream):
    """`trigger()` is `seis.pick.characteristic()`."""
    records = obspy.read()
    old = STREAMS[stream](records).trigger(theirs, **params)
    new = pick.characteristic(seis.Spool.from_obspy(records), method, **params)
    close(as_rows(new), as_rows(old), 1e-9)


@pytest.mark.parametrize("stream", STREAMS)
def test_what_goes_through_obspy(stream):
    """Samples in gaps and before the first one are ObsPy's to make."""
    records = obspy.Stream([trace(500), trace(700, start=8.0)])
    span = {"starttime": T0 - 1, "endtime": T0 + 20}
    old = STREAMS[stream](records).merge(fill_value=0)
    old = old.trim(**span, pad=True, fill_value=0)
    through = seis.Spool.from_obspy(records).to_obspy().merge(fill_value=0)
    new = seis.spool(through.trim(**span, pad=True, fill_value=0))
    assert as_rows(new).shape == (1, 2101)
    np.testing.assert_array_equal(as_rows(new), as_rows(old))
