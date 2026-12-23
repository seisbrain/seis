"""`seis.source` on patches, spools and files: as on ObsPy streams."""

from __future__ import annotations

import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from shared import restated
from source_helpers import assert_same_spectra, dataset, labels, s_pick

import seis
from seis import source
from seis.core import _lanes
from seis.core import tables as T
from seis.warnings import ClippedWarning, MissingWaveformWarning

NEW = ["resource_id", "creation_time", "amplitude_id", "magnitude_id"]


def three_rows() -> list[seis.Patch]:
    """The three components of each station and event as a patch."""
    traces = list(dataset().stream)
    threes = [traces[i : i + 3] for i in range(0, len(traces), 3)]
    return [seis.Patch.from_obspy(obspy.Stream(three)) for three in threes]


def with_data(patch: seis.Patch, data: np.ndarray) -> seis.Patch:
    return seis.Patch(data, patch.coords, patch.dims, patch.attrs)


def counts() -> obspy.Stream:
    return obspy.Stream(
        obspy.Trace(np.round(tr.data * 1e9).astype(np.int32), dict(tr.stats))
        for tr in dataset().stream
    )


def gappy() -> obspy.Stream:
    """Records with a gap before the windows, or (of S001) across them."""
    out = obspy.Stream()
    for k, tr in enumerate(dataset().stream):
        mask = np.zeros(tr.stats.npts, dtype=bool)
        first = 3000 if tr.stats.station == "S001" else 300
        mask[first + k : first + 500] = True
        out += obspy.Trace(np.ma.masked_array(tr.data, mask=mask), dict(tr.stats))
    return out


def spectra(waveforms) -> seis.Patch:
    return source.spectra(dataset().catalog, waveforms)


def samples(waveforms) -> pd.DataFrame:
    lanes = _lanes.lanes(source.wood_anderson(waveforms))
    data = [lanes.samples(k).tolist() for k in range(len(lanes))]
    return pd.DataFrame({"id": lanes.ids, "start": lanes.start, "data": data})


def magnitudes(waveforms) -> pd.DataFrame:
    """The amplitudes, with the magnitude of their event."""
    d = dataset()
    out = T.to_tables(source.local_magnitudes(d.catalog, d.inventory, waveforms))
    assert len(out.amplitudes) and len(out.magnitudes)
    mag = out.magnitudes.set_index("event_id")["mag"]
    amplitudes = out.amplitudes.drop(columns=NEW, errors="ignore")
    return amplitudes.assign(mag=mag.reindex(amplitudes["event_id"]).to_numpy())


FUNCTIONS = {
    "spectra": spectra,
    "horizontal_peaks": source.horizontal_peaks,
    "wood_anderson": samples,
    "local_magnitudes": magnitudes,
}


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.filterwarnings("ignore::seis.warnings.SpectrumSkippedWarning")
class TestSameValues:
    def check(self, name, waveforms, stream):
        got, want = FUNCTIONS[name](waveforms), FUNCTIONS[name](stream)
        if isinstance(want, seis.Patch):
            assert len(want.data)
            assert_same_spectra(got, want)
        else:
            assert len(want)
            pd.testing.assert_frame_equal(got, want, check_exact=True)

    @pytest.mark.parametrize("make", [lambda: dataset().stream, counts, gappy])
    def test_spool(self, name, make):
        # (a patch refuses masked samples; ObsPy splits them in a stream)
        self.check(name, seis.spool(make().split()), make())

    def test_patches_of_three_channels(self, name):
        patches = three_rows()
        assert {patch.shape[0] for patch in patches} == {3}
        self.check(name, patches, dataset().stream)
        turned = [patch.transpose("time", "seed_id") for patch in patches]
        self.check(name, seis.Spool(turned), dataset().stream)

    def test_files(self, name, tmp_path):
        path = tmp_path / "a.mseed"
        counts().write(path, "MSEED")
        # (ObsPy's traces in the order of the patches: that of the channels
        # is the order in which a combined spectrum adds them)
        lanes = _lanes.lanes(path)
        order = list(zip(lanes.ids, lanes.start.tolist(), strict=True))
        traces = {(tr.id, tr.stats.starttime.ns): tr for tr in obspy.read(path)}
        self.check(name, path, obspy.Stream(traces[key] for key in order))


class TestWoodAnderson:
    def patch(self, dims=("seed_id", "time")) -> seis.Patch:
        patch = three_rows()[0].update_attrs(data_units="m/s", data_type="velocity")
        return patch.transpose(*dims)

    @pytest.mark.parametrize("dims", [("seed_id", "time"), ("time", "seed_id")])
    def test_patch(self, dims):
        """A patch gives a patch of its channels and times, in metres."""
        patch = self.patch(dims)
        wa = source.wood_anderson(patch)
        assert isinstance(wa, seis.Patch) and wa.dims == dims
        assert wa.attrs["data_units"] == "m"
        assert wa.attrs["data_type"] == "displacement"
        for name in patch.coords:
            assert wa.get_coord(name) == patch.get_coord(name)
        want = source.wood_anderson(dataset().stream[:3])
        np.testing.assert_array_equal(
            wa.transpose("seed_id", "time").data, [tr.data for tr in want.to_obspy()]
        )

    def test_clipped_channels(self):
        """They are left out; the others stay, if any."""
        patch = self.patch()
        low = 0.02 * np.abs(patch.data).max(axis=1, keepdims=True)
        held = np.clip(patch.data, -low, low)
        one = patch.data.copy()
        one[1] = held[1]
        with pytest.warns(ClippedWarning, match="1 record"):
            wa = source.wood_anderson(with_data(patch, one))
        assert wa.get_array("channel").to_pylist() == ["HHZ", "HHE"]
        np.testing.assert_array_equal(wa.data, source.wood_anderson(patch).data[[0, 2]])
        every = with_data(patch, held)
        with pytest.warns(ClippedWarning, match="3 record"):
            wa = source.wood_anderson(every)
        assert wa.shape == (0, patch.shape[1])
        with pytest.warns(ClippedWarning, match="3 record"):
            assert len(source.wood_anderson([every, every])) == 0
        assert source.wood_anderson(every, clip_samples=0).shape == patch.shape

    def test_spool(self):
        assert isinstance(source.wood_anderson(three_rows()), seis.Spool)

    def test_one_trace(self):
        """One of ObsPy's traces gives a spool of one."""
        tr = dataset().stream[0]
        wa = source.wood_anderson(tr)
        assert type(wa) is seis.Spool
        np.testing.assert_array_equal(
            wa[0].data, source.wood_anderson(dataset().stream[:1])[0].data
        )


def test_rows_of_the_same_codes():
    """Codes do not say which of two channels of a patch is meant."""
    z, n, e, *others = dataset().stream

    def waveforms(*three) -> list[seis.Patch]:
        return [seis.Patch.from_obspy(obspy.Stream(three)), *seis.spool(others)]

    two = waveforms(n, restated(z, channel="HHN"), e)
    for name in ("spectra", "horizontal_peaks", "local_magnitudes"):
        with pytest.raises(
            ValueError, match=r"several channels .* codes XX\.S000\.\.HHN"
        ):
            FUNCTIONS[name](two)
    # nor whose record gives the extremes that a window is judged by
    far = [restated(tr, starttime=tr.stats.starttime - 9000) for tr in (n, n)]
    far = seis.Patch.from_obspy(obspy.Stream([far[0], far[1].normalize()]))
    with pytest.raises(ValueError, match=r"several channels .* codes XX\.S000\.\.HHN"):
        spectra([far, *seis.spool(dataset().stream)])
    # channels that are not asked for do not matter
    two = waveforms(z, restated(n, channel="HHZ"), e)
    for name in ("horizontal_peaks", "local_magnitudes"):
        assert len(FUNCTIONS[name](two))


@pytest.mark.parametrize(
    ("units", "accepts"),
    [
        (None, FUNCTIONS),
        ("m/s", ("spectra", "horizontal_peaks", "wood_anderson")),
        ("m*s^-2", ("horizontal_peaks",)),
        ("m", ("horizontal_peaks", "local_magnitudes")),
        ("um/s", ()),
        ("counts", ()),
    ],
)
def test_units_a_patch_states(units, accepts):
    """Samples that a patch states to be in other units are refused."""
    given = [p.update_attrs(data_units=units) for p in three_rows()]
    for name, function in FUNCTIONS.items():
        if name in accepts:
            function(given)
            continue
        with pytest.raises(
            ValueError, match=r"^waveforms: XX\.S000\.\.HH. is in .* not"
        ):
            function(given)
    if units in ("um/s", "counts"):
        with pytest.raises(ValueError, match=r"not in m or m/s or m/s\^2: remove"):
            source.peak_ground_motion(given)
    else:
        source.peak_ground_motion(given)


def test_units_of_the_motion():
    d, patches = dataset(), three_rows()
    acc = [p.update_attrs(data_units="m/s^2") for p in patches]
    source.spectra(d.catalog, acc, motion="acceleration")
    wa = source.wood_anderson(acc, motion="acceleration")
    with pytest.raises(ValueError, match=r'is in m, .* \(now motion="velocity"\)'):
        source.wood_anderson(wa)
    # patches that are not asked for do not matter
    far = [restated(tr, station="FAR") for tr in d.stream[:3]]
    other = seis.Patch.from_obspy(obspy.Stream(far)).update_attrs(data_units="degC")
    assert_same_spectra(spectra([other, *patches]), spectra(patches))


def test_north_and_east_before_one_and_two():
    """An instrument with both pairs is measured on N and E."""
    ne = obspy.Stream(dataset().stream[1:3])
    names = {"HHN": "HH1", "HHE": "HH2"}
    half = obspy.Stream(
        obspy.Trace(tr.data / 2, dict(tr.stats, channel=names[tr.stats.channel]))
        for tr in ne
    )
    expected = source.horizontal_peaks(ne)
    for both in (ne + half, half + ne):
        pd.testing.assert_frame_equal(source.horizontal_peaks(both), expected)


def test_peaks_of_components_in_pieces():
    """Pairs of pieces are measured where they meet: alike to a sample, and
    not where the one begins after the other ends."""
    rng = np.random.default_rng(5)
    north, east = rng.normal(size=(2, 400))
    north[299] = 9.0  # (where one sample is common)
    t0 = obspy.UTCDateTime(2024, 1, 1)

    def pieces(data, channel, *cuts, late=0.0) -> list[obspy.Trace]:
        return [
            obspy.Trace(
                data[a:b],
                dict(station="A", channel=channel, sampling_rate=50.0)
                | dict(starttime=t0 + a / 50 + late),
            )
            for a, b in cuts
        ]

    # common: 100 to 120, 150 to 200 and the sample 299 (50 µs apart)
    stream = pieces(north, "HHN", (0, 120), (150, 200))
    stream += pieces(north, "HHN", (299, 400), late=5e-5)
    stream += pieces(east, "HHE", (100, 200), (200, 300))
    at = np.r_[100:120, 150:200, 299]
    out = source.horizontal_peaks(obspy.Stream(stream)).iloc[0]
    peaks = np.abs(north[at]).max(), np.abs(east[at]).max()
    assert out["larger"] == max(peaks)
    assert out["geometric_mean"] == pytest.approx(np.sqrt(np.prod(peaks)))
    assert out["vector_sum"] == pytest.approx(np.hypot(north[at], east[at]).max())


def test_records_of_another_time_are_not_measured():
    """A channel of which no record holds the pick is left out: neither the
    coda after a clipped record gives its ML, nor the record of another
    event, at another rate, the length of the instrument's windows."""
    stream = dataset().stream
    first = [tr for tr in stream[:24] if tr.stats.station == "S000"]
    others = obspy.Stream(tr for tr in stream if tr not in first)
    coda = [
        tr.slice(s_pick(dataset().catalog, tr) + 2.5)
        for tr in source.wood_anderson(obspy.Stream(first)).to_obspy()
    ]
    rest = source.wood_anderson(others).to_obspy()
    left_out = r"pick: XX\.S000\.\.HHN \(.*event/0\), XX\.S000\.\.HHE \(.*event/0\)$"
    with pytest.warns(MissingWaveformWarning, match=left_out):
        got = magnitudes(obspy.Stream([*coda, *rest]))
    with pytest.warns(MissingWaveformWarning, match=left_out):
        pd.testing.assert_frame_equal(got, magnitudes(rest))

    n = first[1]
    slow = next(tr for tr in others if tr.id == n.id)
    codes = {name: slow.stats[name] for name in ("network", "station", "channel")}
    start = slow.stats.starttime
    slow = obspy.Trace(slow.data[::2], dict(codes, starttime=start, sampling_rate=50.0))
    without = obspy.Stream(tr for tr in stream if tr.id != n.id)
    spec = spectra(without)
    with pytest.warns(MissingWaveformWarning, match=r"HHN \(.*event/0\)$"):
        both = spectra(without + slow)
    first = labels(spec, "event_id")[0]
    got, expected = (s.select(event_id=first) for s in (both, spec))
    assert len(expected.data) == 8 * 4 - 1
    assert_same_spectra(got, expected)


def test_the_record_that_holds_the_window():
    """Of two records of a channel that hold the pick, the one that holds
    more of the window is measured, whichever comes first."""
    stream = dataset().stream
    for function, records in (
        (spectra, stream),
        (magnitudes, source.wood_anderson(stream).to_obspy()),
    ):
        ends = [s_pick(dataset().catalog, tr) + 2 for tr in records[:3]]
        short = [tr.slice(None, t) for tr, t in zip(records[:3], ends, strict=True)]
        got = function(obspy.Stream([*short, *records]))
        expected = function(records)
        if function is spectra:
            assert_same_spectra(got, expected)
        else:
            pd.testing.assert_frame_equal(got, expected)


def long_records() -> obspy.Stream:
    """A record of both events for each channel, after one of no picked
    station, with the records of S001 twice as long as the others'."""
    d, out = dataset(), obspy.Stream()
    for code in dict.fromkeys(tr.id for tr in d.stream):
        first, second = (tr for tr in d.stream if tr.id == code)
        rate = first.stats.sampling_rate
        gap = round((second.stats.starttime - first.stats.starttime) * rate)
        data = np.zeros(gap + second.stats.npts * (2 if ".S001." in code else 1))
        data[: first.stats.npts] = first.data
        data[gap : gap + second.stats.npts] = second.data
        out += obspy.Trace(data, dict(first.stats, npts=len(data)))
    other = out[0].copy()
    other.stats.station = "FAR"
    return obspy.Stream([other, *out])


@pytest.mark.filterwarnings("ignore::seis.warnings.MissingWaveformWarning")
def test_each_row_is_of_its_channel():
    """What is measured on a channel does not depend on the others, and a
    record that holds several events is measured for each."""
    stream = long_records()
    patches = [seis.Patch.from_obspy(stream[i : i + 3]) for i in range(1, 25, 3)]
    given = seis.Spool([seis.Patch.from_obspy(stream[0]), *patches])
    spec = spectra(given)
    assert len(spec.data) == 2 * 8 * 4
    amplitudes = magnitudes(given)
    assert len(amplitudes) == 2 * 8 * 2
    for tr in stream[1:]:
        codes = dict(station=tr.stats.station, channel=tr.stats.channel)
        alone = spectra(tr)
        both = spec.select(**codes)
        alone = alone.select(combined=~alone.get_array("combined"))
        assert len(both.data) == 2
        np.testing.assert_array_equal(both.data, alone.data)
        for name in ("noise", "weight", "snr"):
            np.testing.assert_array_equal(both.get_array(name), alone.get_array(name))
        rows = amplitudes.query("station == @codes['station']")
        rows = rows[rows["channel"] == codes["channel"]]
        assert len(rows) == (0 if tr.stats.channel == "HHZ" else 2)
        for when, value in zip(
            rows["reference"], rows["generic_amplitude"], strict=True
        ):
            start = obspy.UTCDateTime(ns=when.value) - 1.0
            window = tr.slice(start, start + 15.0)
            assert value == pytest.approx(np.abs(window.data).max(), rel=1e-12)


def test_only_the_records_used_are_read(tmp_path):
    """The patches with a channel of a picked station, and no other file."""
    d, near, far = dataset(), tmp_path / "near.mseed", tmp_path / "far.mseed"
    other = [restated(tr, station="FAR") for tr in d.stream]
    obspy.Stream(d.stream).write(near, "MSEED")
    obspy.Stream(other).write(far, "MSEED")
    spool = seis.spool([near, far])
    far.unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(source.spectra(d.catalog, spool).data)
    with pytest.raises((OSError, ValueError), match=r"far\.mseed"):
        spool.load()


def test_rows_join_to_patches():
    """``patch`` is the place of each row's patch among those given."""
    patches = three_rows()
    for function in (source.peak_ground_motion, source.clipped_traces):
        table = function(patches)
        assert table["patch"].tolist() == [
            k for k in range(len(patches)) for _ in "ZNE"
        ]
