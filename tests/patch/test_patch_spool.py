"""`seis.Spool` and `seis.spool()`."""

from __future__ import annotations

import io
import pickle
import warnings
from fractions import Fraction

import numpy as np
import obspy
import pytest
from patch_helpers import START, make_patch, numbered

import seis
import seis.exceptions as se
import seis.warnings as sw
from seis.core import _lanes


def hours(*firsts, n=100, **kwargs):
    """Patches of `n` samples at 100 Hz from these samples."""
    return [
        make_patch(n=n, start=START + np.timedelta64(10 * k, "ms"), **kwargs)
        for k in firsts
    ]


@pytest.fixture(scope="module")
def stream():
    """Two stations with three components, 30 s."""
    st = obspy.read()
    other = st.copy()
    for trace in other:
        trace.stats.station = "FUR"
        trace.data = trace.data * 2
    return st + other


def cable(start, step=1.0, n=1000, dtype="f8"):
    """Two samples of each channel of a cable, from the distance `start` (m)
    on; a channel's samples tell where it was recorded."""
    distance = (start + step * np.arange(n)).astype(dtype)
    coords = {
        "distance": seis.get_coord(distance, units="m"),
        "time": make_patch(n=2).coords["time"],
    }
    data = np.repeat(start + step * np.arange(n)[:, None], 2, axis=1)
    return seis.Patch(data, coords, ("distance", "time"))


def windows(at, length, overlap):
    """The channels of a section at `at` in the windows of a length (m) that it
    fills, counted from its first."""
    far, step = np.abs(at - at[0]), abs(at[1] - at[0])
    starts = np.arange(0, far[-1] + step - length + 1e-6, length - overlap)
    return [at[(far > k - 1e-6) & (far < k + length - 1e-6)] for k in starts]


def assert_channels(spool, samples, moved):
    """The patches hold these channels, each once and in this order, labelled
    within `moved` (m) of where they were recorded."""

    def first(channels):
        return channels[0], len(channels)

    found = sorted(spool, key=lambda patch: first(patch.data[:, 0]))
    order = sorted(range(len(samples)), key=lambda k: first(samples[k]))
    assert len(found) == len(order)
    for patch, k in zip(found, order, strict=True):
        np.testing.assert_array_equal(patch.data[:, 0], samples[k])
        distance = patch.get_array("distance")
        np.testing.assert_allclose(distance, samples[k], rtol=0, atol=moved)


def write_records(
    path,
    starts,
    counts,
    rate=99.98,
    station="ABC",
    channel="HHZ",
    first=0,
    dtype="i4",
    **kwargs,
):
    """
    Add records to a miniSEED file, each with its own start (nanoseconds).

    The samples count on from `first`.
    """
    with open(path, "ab") as file:
        for start, count in zip(starts, counts, strict=True):
            record = io.BytesIO()
            header = {
                "network": "XX",
                "station": station,
                "channel": channel,
                "sampling_rate": rate,
                "starttime": obspy.UTCDateTime(ns=int(start)),
            }
            data = np.arange(first, first + count, dtype=dtype)
            obspy.Trace(data, header).write(
                record, "MSEED", **{"reclen": 512, "encoding": "STEIM2"} | kwargs
            )
            file.write(record.getvalue())
            first += count


def record_starts(counts, rate=99.98, first=1_700_000_000_123_456_000):
    """The starts of the records of one recording, whole microseconds."""
    at = np.cumsum([0, *counts[:-1]])
    return [(first + round(int(k) * 1e9 / rate)) // 1000 * 1000 for k in at]


def assert_reads_as_obspy(path, late=0):
    """
    Each channel has ObsPy's traces: as many, and their times and samples.

    The last sample's time may differ by a microsecond, to which ObsPy
    rounds, and is later by `late` nanoseconds. Returns the spool.
    """
    spool = seis.spool(path)

    def order(trace):
        return trace.id, trace.stats.starttime, trace.stats.npts, trace.data[0]

    found = sorted(spool.to_obspy(), key=order)
    for a, b in zip(found, sorted(obspy.read(path), key=order), strict=True):
        assert a.id == b.id
        assert a.stats.starttime == b.stats.starttime
        assert abs(a.stats.endtime.ns - b.stats.endtime.ns - late) <= 1000
        np.testing.assert_array_equal(a.data, b.data)
    return spool


class TestContainer:
    def test_iteration_and_indexing(self):
        patches = hours(0, 200, 400)
        spool = seis.Spool(patches)
        assert len(spool) == 3
        assert list(spool) == patches
        assert spool[0] == patches[0] and spool[-1] == patches[2]
        assert isinstance(spool[1:], seis.Spool)
        assert list(spool[::-1]) == patches[::-1]
        for index in (3, -4):
            with pytest.raises(IndexError, match="a spool of 3"):
                spool[index]
        with pytest.raises((TypeError, AttributeError)):
            spool["a"]
        assert repr(spool) == "<seis.Spool of 3 patches>"
        assert repr(spool[:1]) == "<seis.Spool of 1 patch>"

    def test_empty(self):
        spool = seis.Spool()
        assert len(spool) == 0 and list(spool) == []
        assert len(spool.chunk(time=None)) == 0

    def test_only_patches(self):
        with pytest.raises(TypeError, match=r"str is not a seis\.Patch"):
            seis.Spool(["a"])
        patch = make_patch()
        assert list(seis.Spool(patch)) == [patch]

    def test_pickle(self):
        spool = seis.Spool(hours(0, 200))
        assert pickle.loads(pickle.dumps(spool)) == spool

    def test_equality(self, stream, tmp_path):
        """As DASCore's: equal patches in the same order, no file read."""
        spool = seis.Spool(hours(0, 100))
        assert spool == seis.Spool(hours(0, 100))
        assert spool != seis.Spool(hours(100, 0)) and spool != spool[:1]
        assert spool != list(spool)
        # joined, so not read yet, and without the id that files give
        assert spool.chunk(time=None) == seis.Spool(hours(0, 100)).chunk(time=None)
        first, last = spool
        silent = seis.Patch(last.data * 0, last.coords, last.dims, last.attrs)
        assert spool.chunk(time=None) != seis.Spool([first, silent]).chunk(time=None)
        paths = [tmp_path / "a.mseed", tmp_path / "b.mseed"]
        stream.write(paths[0], "MSEED")
        files = seis.spool(paths[0])
        assert files == seis.spool(paths[0])
        assert files.select(station="FUR") != files
        other = stream.copy()
        other[0].data = other[0].data + 1
        other.write(paths[1], "MSEED")
        assert files != seis.spool(paths[1])
        with pytest.raises(TypeError, match="unhashable"):
            hash(spool)


class TestSelect:
    def test_attrs_and_labels(self):
        spool = seis.Spool(
            [
                make_patch(stations=("A",), tag="x", gain=1),
                make_patch(stations=("B",), tag="y", gain=2),
            ]
        )
        assert len(spool.select(tag="x")) == 1
        assert len(spool.select(tag=["x", "y"])) == 2
        assert len(spool.select(tag=np.array(["x", "*"]))) == 1
        assert len(spool.select(gain=np.array([2, 3]))) == 1
        assert len(spool.select(gain=2)) == 1
        assert len(spool.select(gain=(0, 5))) == 2
        assert len(spool.select(gain=None)) == 2
        assert len(spool.select(station="B")) == 1
        assert len(spool.select(station="[AB]")) == 2
        assert len(spool.select(station="C")) == 0
        assert len(spool.select(station=np.array(["B", "*"]))) == 1
        with pytest.raises(ValueError, match="text is selected by"):
            spool.select(station=("A", "B"))
        with pytest.raises(ValueError, match="channel"):
            spool.select(channel=np.array([0]))

    def test_numbers_are_times_wherever_the_times_are(self):
        strain = seis.Patch(np.zeros(3), {"distance": [0.0, 1.0, 2.0]}, "distance")
        spool = seis.Spool([strain, *hours(0, 200)])
        start = START.astype("i8") / 1e9
        assert len(spool.select(time=(start + 1.5, start + 2.5))) == 1

    @pytest.mark.parametrize(
        "end", ["2024-01-01T00:00:02.5", START + np.timedelta64(2500, "ms"), None]
    )
    def test_times_cut_the_members(self, end):
        spool = seis.Spool(hours(0, 200, 400))
        if end is None:  # seconds since 1970, past what float nanoseconds hold
            end = float(START.astype("i8") // 10**9) + 2.5
        cut = spool.select(time=(None, end))
        assert [p.shape for p in cut] == [(2, 100), (2, 51)]

    def test_samples(self):
        spool = seis.Spool(hours(0, 200))
        cut = spool.select(time=(5, 10), samples=True)
        assert [p.shape for p in cut] == [(2, 5), (2, 5)]

    def test_unknown_names(self):
        with pytest.raises(ValueError, match="depth"):
            seis.Spool(hours(0)).select(depth=(0, 1))


class TestChunk:
    def test_adjacent_patches_join(self):
        whole = make_patch(n=300)
        parts = [whole.select(time=(k, k + 100), samples=True) for k in (200, 0, 100)]
        (joined,) = seis.Spool(parts).chunk(time=None)
        np.testing.assert_array_equal(joined.get_array("time"), whole.get_array("time"))
        np.testing.assert_array_equal(joined.data, whole.data)

    def test_a_gap_below_the_tolerance_closes(self):
        """As DASCore, a fifth of a step: later labels move onto one grid."""
        late = make_patch(start=START + np.timedelta64(1002, "ms"))
        (joined,) = seis.Spool([make_patch(), late]).chunk(time=None)
        assert joined.shape == (2, 200)
        assert joined.get_coord("time").max() == START + np.timedelta64(1990, "ms")

    def test_stations_stay_apart(self):
        """Each whole, though dasrust takes them for pieces of one recording
        where they start together and refuses them where they do not."""
        stations = ["A", "B", "C"]
        parts = []
        for k, name in enumerate(stations):
            for hour in (0, 1):
                header = {"network": "XX", "station": name, "channel": "HHZ"}
                start = obspy.UTCDateTime(2024, 1, 1, hour) + (0, 0.004, 0.5)[k]
                header |= {"sampling_rate": 100.0, "starttime": start}
                data = np.arange(360_000 if hour == 0 else 1000) + k
                parts.append(obspy.Trace(data, header))
        stream = obspy.Stream(parts)
        for traces in (stream[1::2], stream):
            joined = seis.spool(traces).chunk(time=None)
            assert [p.get_array("station")[0].as_py() for p in joined] == stations
            for patch, name in zip(joined, stations, strict=True):
                (expected,) = traces.select(station=name).copy().merge()
                np.testing.assert_array_equal(patch.data[0], expected.data)
                (back,) = patch.to_obspy()
                assert back.stats.starttime == expected.stats.starttime

    @pytest.mark.parametrize("held", ["coordinate", "attr", "none"])
    def test_codes_decide_what_joins(self, held):
        """Those of all channels; patches without codes join as DASCore's."""

        def patch(station, start):
            like = make_patch(start=START + np.timedelta64(start, "s"))
            coords, attrs = {"time": like.coords["time"]}, {}
            dims = ("channel", "time")
            if held == "coordinate":
                coords["station"] = ("channel", station)
            if held == "attr":
                attrs["station"] = station[0]
            return seis.Patch(like.data, coords, dims, attrs)

        first, then = ["ANMO", "COLA"], ["COLA", "ANMO"]
        joined = seis.Spool([patch(first, 0), patch(first, 1)]).chunk(time=None)
        assert [p.shape for p in joined] == [(2, 200)]
        joined = seis.Spool([patch(first, 0), patch(then, 1)]).chunk(time=None)
        # each channel with its own; an attr names them all alike
        shapes = {"coordinate": [(1, 200)] * 2, "attr": [(2, 100)] * 2}
        assert [p.shape for p in joined] == shapes.get(held, [(2, 200)])

    @pytest.mark.parametrize("seed", range(12))
    def test_files_that_group_their_channels_differently(self, tmp_path, seed):
        """Each channel has the stretches of ObsPy's merge, whatever the
        other channels of its files do."""
        rng = np.random.default_rng(seed)
        stations = ["A", "B", "C", "D"][: rng.integers(2, 5)]
        paths, stream = [], obspy.Stream()
        for day in range(4):
            traces = []
            for station in stations:
                # what the station recorded of the 1000 samples of a day, and
                # in some files a little of the day before too
                cuts = rng.choice(np.arange(1, 1000), 2 * rng.integers(0, 3), False)
                first = -50 if day and rng.random() < 0.2 else 0
                for start, stop in np.r_[first, np.sort(cuts), 1000].reshape(-1, 2):
                    numbers = np.arange(start, stop, dtype=np.int32) + 1000 * day
                    start = obspy.UTCDateTime(2024, 1, 1) + numbers[0] / 100
                    header = {"network": "XX", "station": station, "channel": "HHZ"}
                    header |= {"starttime": start, "sampling_rate": 100.0}
                    traces.append(obspy.Trace(numbers, header))
            if rng.random() < 0.3:  # (a file without one of them)
                gone = rng.choice(stations)
                traces = [tr for tr in traces if tr.stats.station != gone]
            paths.append(tmp_path / f"{day}.mseed")
            obspy.Stream(traces).write(paths[-1], "MSEED")
            stream += obspy.Stream(traces)

        def stretches(stream):
            return sorted(
                (tr.id, tr.stats.starttime.ns, tr.data.tolist()) for tr in stream
            )

        expected = stretches(stream.merge(1).split())
        files = seis.spool([paths[k] for k in rng.permutation(4)])
        assert stretches(files.chunk(time=None).to_obspy()) == expected
        for station in stations:
            one = files.select(station=station).chunk(time=None).to_obspy()
            own = [part for part in expected if f".{station}." in part[0]]
            assert stretches(one) == own

    def test_channels_that_go_on_together_stay_together(self):
        """A patch is cut where a channel has another next piece, and only
        there. No samples are copied for it."""

        def patch(stations, start):
            start = START + np.timedelta64(start, "s")
            whole = make_patch(1000, stations, start=start)
            return seis.Patch(whole.data, whole.coords, whole.dims)

        late = [patch("A", 500), patch("AB", 900)]
        parts = [patch("ABC", 0), patch("AB", 10), patch("C", 12), *late]
        joined = seis.Spool(parts).chunk(time=None)
        assert [(p.get_array("station").to_pylist(), p.shape[1]) for p in joined] == [
            (["A", "B"], 2000),
            (["C"], 1000),
            (["C"], 1000),
            (["A"], 1000),
            (["A", "B"], 1000),
        ]
        assert np.shares_memory(joined[1].data, parts[0].data)

    def test_the_numbers_of_channels_only_count(self):
        """B is the second channel of one file and the first of the next."""
        whole = numbered(make_patch(n=200, stations="AB"))
        first = whole.select(time=(0, 100), samples=True)
        then = whole.select(time=(100, 200), samples=True).select(station="B")
        then = numbered(then, [0])
        spool = seis.Spool([first, then]).chunk(time=None)
        assert [p.get_array("channel").tolist() for p in spool] == [[0], [1]]
        np.testing.assert_array_equal(spool[1].data, whole.data[1:])

    def test_single_samples(self):
        """A patch of one knows its step, so it joins both its neighbours."""
        whole = make_patch(n=1006)
        ends = [(0, 1000), (1000, 1001), (1001, 1006)]
        parts = [whole.select(time=range, samples=True) for range in ends]
        (joined,) = seis.Spool(parts).chunk(time=None)
        np.testing.assert_array_equal(joined.data, whole.data)
        assert joined.coords["time"] == whole.coords["time"]
        (joined,) = seis.Spool(parts[1:]).chunk(time=None)
        assert joined.shape == (2, 6)

    def test_channels_of_one_code_go_by_their_numbers(self):
        """A cable's code is its recorder's, so other numbers are others."""

        def patch(first, start):
            start = START + np.timedelta64(start, "s")
            like = make_patch(100, ["DAS"] * 3, start=start)
            return numbered(like, np.arange(first, first + 3))

        joined = seis.Spool([patch(0, 0), patch(0, 1)]).chunk(time=None)
        assert [p.shape for p in joined] == [(3, 200)]
        joined = seis.Spool([patch(0, 0), patch(1, 1)]).chunk(time=None)
        assert [p.shape for p in joined] == [(3, 100)] * 2

    def test_spectra_join_by_their_codes(self):
        """The codes lie along one of two dimensions. (dasrust compares only
        the first and the last station.)"""
        spectra = []
        for stations in ("ABD", "ACD"):
            patch = make_patch(400, stations).stft("boxcar", None, time=1.0)
            spectra.append(patch)
        for spool in (spectra, spectra[::-1]):
            joined = seis.Spool(spool).chunk(time=None)
            held = [s for p in joined for s in p.get_array("station").to_pylist()]
            assert sorted(held) == ["A", "B", "C", "D"]
            assert all(p.shape[1:] == spectra[0].shape[1:] for p in joined)

    def test_codes_that_cannot_be_read(self):
        time = make_patch().coords["time"]
        station = ("time", ["A"] * 100)
        odd = seis.Patch(np.zeros(100), {"time": time, "station": station}, "time")
        with pytest.raises(ValueError, match="patch 1: its station lies along time"):
            seis.Spool([make_patch(), odd]).chunk(time=None)

    @pytest.mark.parametrize("rate", [99.0, 99.99])
    def test_other_rates_stay_apart(self, rate):
        """DASCore puts steps up to 5 % apart on one grid, seconds from where
        the samples were recorded. Patches without codes join where no sample
        moves by more than an interval."""
        header = {"station": "A", "channel": "HHZ", "sampling_rate": 100.0}
        start = obspy.UTCDateTime(2024, 1, 1)
        first = obspy.Trace(np.zeros(1000), header | {"starttime": start})
        then = header | {"starttime": start + 10, "sampling_rate": rate}
        spool = seis.spool([first, obspy.Trace(np.ones(1000), then)])
        joined = spool.chunk(time=None)
        assert [p.shape for p in joined] == [(1, 1000)] * 2
        assert joined[1].get_coord("time").min() == np.datetime64("2024-01-01T00:00:10")
        bare = [seis.Patch(p.data, {"time": p.coords["time"]}, p.dims) for p in spool]
        shapes = [p.shape for p in seis.Spool(bare).chunk(time=None)]
        assert shapes == ([(1, 1000)] * 2 if rate == 99.0 else [(1, 2000)])

    @pytest.mark.parametrize("sign", [1, -1])
    @pytest.mark.parametrize("overlap", [None, 0, 20])
    def test_other_spacings_stay_apart(self, sign, overlap):
        """Steps up to 5 % apart on one grid labelled the channel recorded at
        1000 m 1019.99 m (dasrust #75)."""
        parts = [cable(0.0, sign), cable(1000.0 * sign, 1.04 * sign)]
        own = [part.data[:, 0] for part in parts]
        if overlap is None:
            joined = seis.Spool(parts).chunk(distance=None)
        else:
            joined = seis.Spool(parts).chunk(distance=100, overlap=overlap)
            own = [w for at in own for w in windows(at, 100, overlap)]
        assert_channels(joined, own, 1e-9)

    @pytest.mark.parametrize("off", [0.0, 0.15, -0.15, -5.0])
    @pytest.mark.parametrize(
        ("step", "dtype"), [(1.0, "f8"), (-1.0, "f8"), (0.1, "f8"), (0.25, "f4")]
    )
    def test_channels_of_one_spacing_join(self, step, dtype, off):
        """Also where the next one starts a little off, or was recorded too."""
        start = (1000 + off) * step
        parts = [cable(0.0, step, dtype=dtype), cable(start, step, dtype=dtype)]
        twice = 5 if off == -5 else 0
        whole = np.concatenate([parts[0].data[:, 0], parts[1].data[twice:, 0]])
        moved = abs(step) * (abs(off) if abs(off) < 1 else 0) + 1e-4
        joined = seis.Spool(parts).chunk(distance=None)
        assert_channels(joined, [whole], moved)
        length = 100 * abs(step)
        joined = seis.Spool(parts).chunk(distance=length, keep_partial=True)
        cut = [whole[k : k + 100] for k in range(0, len(whole), 100)]
        assert_channels(joined, cut, moved)

    def test_a_spacing_held_back(self):
        """The even spacing of both would move the 1000th channel by 0.25 m."""
        parts = [cable(0.0), cable(1000.0, 1.0005)]
        whole = np.concatenate([part.data[:, 0] for part in parts])
        joined = seis.Spool(parts).chunk(distance=None)
        assert_channels(joined, [whole], 0.2002)
        moved = np.abs(joined[0].get_array("distance") - whole).max()
        assert moved > 0.199

    @pytest.mark.parametrize("sign", [1, -1])
    @pytest.mark.parametrize("drift", [False, True])
    def test_joining_sections_again(self, sign, drift):
        """Loses no channel: on one grid the last label of the second section
        came 0.07 m from the first of the third, as if recorded twice."""
        starts, step, n = [0.0, 100.0, 197.1], [1.0, 0.971, 0.971], 100
        if drift:  # 32 sections, each 0.19 m further off
            starts, step, n = np.arange(32) * 9.81, [1.0] * 32, 10
        parts = [
            cable(sign * at, sign * by, n) for at, by in zip(starts, step, strict=True)
        ]
        want = np.sort(np.concatenate([part.data[:, 0] for part in parts]))
        once = seis.Spool(parts).chunk(distance=None)
        turns = seis.Spool(parts[:1])
        for part in parts[1:]:
            turns = seis.Spool([*turns, part]).chunk(distance=None)
        for made in (once, once.chunk(distance=None), turns):
            found = np.sort(np.concatenate([p.data[:, 0] for p in made]))
            np.testing.assert_array_equal(found, want)
            for patch in made:
                assert (np.diff(sign * patch.data[:, 0]) > 0).all()

    @pytest.mark.parametrize(("step", "patches"), [(25, 1), (26, 2)])
    def test_whole_numbers(self, step, patches):
        """Channel numbers 25 apart join; 26 apart, they stay apart from them."""
        labels = [
            k + by * np.arange(100, dtype="i4") for k, by in ((0, 25), (2500, step))
        ]
        parts = [
            seis.Patch(at.astype("f8"), {"channel": at}, "channel") for at in labels
        ]
        joined = seis.Spool(parts).chunk(channel=None)
        assert len(joined) == patches
        for of in (lambda p: p.data, lambda p: p.get_array("channel")):
            found = np.sort(np.concatenate([of(patch) for patch in joined]))
            np.testing.assert_array_equal(found, np.concatenate(labels))

    def test_joining_in_turns(self):
        """As in one call, also where the starts are off the grid."""
        starts = START + np.array([0, 1001, 1999]).astype("m8[ms]")
        parts = [make_patch(start=start) for start in starts]
        whole = seis.Spool(parts).chunk(time=None)
        two = seis.Spool(parts[:2]).chunk(time=None)
        assert seis.Spool([*two, parts[2]]).chunk(time=None) == whole
        assert [p.shape for p in whole] == [(2, 300)]

    def test_stations_join_along_the_channels(self):
        """Codes are compared along time only."""
        parts = []
        for k, name in enumerate(["ANMO", "COLA"]):
            coords = {"distance": [10.0 * k, 10.0 * k + 5]}
            coords["station"] = ("distance", [name, name])
            coords["time"] = make_patch().coords["time"]
            parts.append(seis.Patch(np.full((2, 100), k), coords, ("distance", "time")))
        (joined,) = seis.Spool(parts).chunk(distance=None)
        assert joined.get_array("station").to_pylist() == ["ANMO"] * 2 + ["COLA"] * 2

    def test_overlap_along_another_dimension_than_time_is_refused(self):
        """Regression (#204): of the spectra of several events, which count
        from 0 in each patch, only those of the first were kept."""

        def spectra(first, last, highest=4.0):
            rows = np.arange(first, last + 1)
            coords = {"spectrum": rows, "frequency": [1.0, 2.0, highest]}
            data = np.repeat(rows[:, None], 3, 1)
            return seis.Patch(data, coords, ("spectrum", "frequency"))

        # rows at other frequencies do not overlap
        parts = [spectra(0, 3), spectra(0, 2, 5.0), spectra(4, 6), spectra(3, 4, 5.0)]
        whole = [spectra(0, 6), spectra(0, 4, 5.0)]
        assert seis.Spool(parts).chunk(spectrum=None) == seis.Spool(whole)
        spool = seis.Spool([*parts, spectra(6, 9)])
        match = r"spectrum: the patch from 6 to 9 overlaps .*concatenate\(spectrum=None"
        for length in (None, 2):
            with pytest.raises(ValueError, match=match):
                spool.chunk(spectrum=length)

    def test_gaps_stay(self):
        spool = seis.Spool(hours(0, 100, 250)).chunk(time=...)
        assert [p.shape for p in spool] == [(2, 200), (2, 100)]

    def test_dtypes_stay_apart(self):
        (first, then) = hours(0, 100)
        counts = seis.Patch(then.data.astype("i4"), then.coords, then.dims, then.attrs)
        spool = seis.Spool([first, counts, *hours(200)]).chunk(time=None)
        assert [p.dtype for p in spool] == ["f4", "i4", "f4"]
        assert pickle.loads(pickle.dumps(spool)) == spool
        assert len(spool.to_obspy()) == 6

    def test_patches_that_do_not_join_change_nothing(self):
        """Patches join by steps within 5 % of one another, and those of
        another dtype are not among them, nor is their other unit."""

        def patch(start, step, dtype="f4", units="m"):
            time = np.datetime64(START, "ns") + np.arange(10) * step + start
            distance = seis.get_coord([0.0, 10.0], units=units)
            coords = {"distance": distance, "time": time}
            return seis.Patch(np.ones((2, 10), dtype), coords, ("distance", "time"))

        ms = np.timedelta64(1_000_000, "ns")
        near = [patch(0 * ms, 100 * ms), patch(1000 * ms, 104 * ms)]
        (joined,) = seis.Spool(near).chunk(time=None)
        other = patch(5000 * ms, 98 * ms, "i4", "km")
        spool = seis.Spool([*near, other]).chunk(time=None)
        assert spool == seis.Spool([joined, other])
        spool = seis.Spool([near[0], other]).chunk(distance=None)
        assert [p.shape for p in spool] == [(2, 10)] * 2

    def test_what_cannot_join_is_refused_at_once(self):
        """Not when the patch is taken from the spool."""
        near, far = (
            seis.Patch(np.zeros(2), {"distance": coord}, "distance")
            for coord in (
                seis.get_coord([0.0, 1.0], units="m"),
                seis.get_coord([200.0, 300.0], units="cm"),
            )
        )
        with pytest.raises(NotImplementedError, match="in several units"):
            seis.Spool([near, far]).chunk(distance=None)

    def test_patches_without_samples_are_left_out(self):
        spool = seis.Spool([make_patch(), make_patch(n=700)])
        late = spool.select(time=(500, 600), samples=True)
        assert [p.shape for p in late.chunk(time=None)] == [(2, 100)]

    def test_lengths(self):
        """Of each channel, across patches, from the first sample on and again
        after a gap."""
        whole = make_patch(n=1000)
        parts = [whole.select(time=k, samples=True) for k in ((0, 330), (330, 450))]
        parts.append(whole.select(time=(700, 1000), samples=True))
        spool = seis.Spool(parts)
        (joined, after) = spool.chunk(time=None)

        def cut(patch, *places):
            return [patch.select(time=at, samples=True) for at in places]

        def same(chunks, expected):
            assert len(chunks) == len(expected)
            for one, other in zip(chunks, expected, strict=True):
                np.testing.assert_array_equal(one.data, other.data)
                assert one.coords["time"] == other.coords["time"]

        twos = [*cut(joined, (0, 200), (200, 400)), *cut(after, (0, 200))]
        same(spool.chunk(time=2), twos)
        same(spool.chunk(time=(2000, "ms")), twos)
        same(spool.chunk(time=np.timedelta64(2, "s")), twos)
        ends = [*twos[:2], *cut(joined, (400, 450)), twos[2], *cut(after, (200, 300))]
        same(spool.chunk(time=2, keep_partial=True), ends)
        lapped = [*cut(joined, (0, 200), (150, 350)), *cut(after, (0, 200))]
        same(spool.chunk(time=2, overlap=0.5), lapped)
        # (a length that no stretch has is refused, as DASCore's)
        with pytest.raises(ValueError, match="keep_partial=True"):
            spool.chunk(time=60)
        other = make_patch(700, ["ANTO"])
        (one,) = seis.Spool([*parts, other]).chunk(time=6)
        assert one.coords["station"].values.to_pylist() == ["ANTO"]

    def test_aligned_windows(self):
        """Start at multiples of the distance between them from 1970 on, whatever
        a record begins with; those that are not full are left out."""
        late = make_patch(n=1000, start=START + np.timedelta64(730, "ms"))
        parts = [
            late.select(time=(0, 400), samples=True),
            late.select(time=(450, 1000), samples=True),
        ]
        second = np.timedelta64(1, "s")

        def starts(**options):
            out = seis.Spool(parts).chunk(time=1.0, align=True, **options)
            assert all(patch.shape[1] == 100 for patch in out) or options
            return [(p.get_array("time")[0] - START) / second for p in out]

        assert starts() == [1, 2, 3, 6, 7, 8, 9]
        halves = [*np.arange(2, 8) / 2, *np.arange(11, 20) / 2]
        assert starts(overlap=0.5) == halves
        assert starts(keep_partial=True) == [0.73, 1, 2, 3, 4, 5.23, 6, 7, 8, 9, 10]
        with pytest.raises(ValueError, match="align"):
            seis.Spool(parts).chunk(time=None, align=True)

    @pytest.mark.parametrize("off", [0, 1, -1, -100, -110])
    def test_aligned_windows_of_a_clock_that_is_ahead(self, off):
        """A sample up to a hundredth of the interval early is the first of its
        window; its time stays."""
        start = START + np.timedelta64(off, "us")
        out = seis.Spool([make_patch(n=1000, start=start)]).chunk(time=2.0, align=True)
        assert [patch.shape[1] for patch in out] == [200] * len(out)
        first = (
            START + np.arange(5) * np.timedelta64(2, "s") + np.timedelta64(off, "us")
        )
        if off < -100:
            first = first[:-1] + np.timedelta64(10, "ms")
        starts = [patch.get_array("time")[0] for patch in out]
        np.testing.assert_array_equal(starts, first)

    def test_conflicts(self):
        first, then = hours(0, 100)
        spool = seis.Spool([first.update_attrs(gain=1), then.update_attrs(gain=2)])
        with pytest.raises(ValueError, match=r"gain .*`conflict`"):
            spool.chunk(time=None)
        for conflict, kept in (("drop", None), ("keep_first", 1)):
            (joined,) = spool.chunk(time=None, conflict=conflict)
            assert joined.attrs.get("gain") == kept and joined.shape == (2, 200)
        with pytest.raises(ValueError, match='conflict: "keep" is not one of'):
            spool.chunk(time=None, conflict="keep")

    def test_wrong_use(self):
        spool = seis.Spool(hours(0))
        with pytest.raises(TypeError, match="one dimension"):
            spool.chunk()
        for wrong in ({"time": "long"}, {"time": (1, "grams")}, {"time": -1.0}):
            with pytest.raises(ValueError, match=r"time|greater than 0"):
                spool.chunk(**wrong)
        with pytest.raises(ValueError, match=r"1 g: .*must have units of time"):
            spool.chunk(time=1.0, overlap=(1, "grams"))
        with pytest.raises(ValueError, match="depth: patch 0 has no such"):
            spool.chunk(depth=None)
        (spectrum,) = hours(0)
        spool = seis.Spool([*hours(0), spectrum.dft("time")])
        with pytest.raises(ValueError, match="time: patch 1 has no such"):
            spool.chunk(time=None)


class TestConcatenate:
    def test_stations(self):
        """Of the same times, in one patch; no samples are read before."""
        names = [["ANMO"], ["COLA"], ["HRV", "KONO"]]
        parts = [
            make_patch(stations=tuple(of), start=START + np.timedelta64(hour, "h"))
            for hour in (0, 1)
            for of in names
        ]
        spool = seis.Spool(parts).detrend("time")
        out = spool.concatenate(seed_id=None)
        assert [patch.shape for patch in out] == [(4, 100)] * 2
        assert out[0]._raw.is_pending
        for patch, of in zip(out, (parts[:3], parts[3:]), strict=True):
            want = np.concatenate([p.detrend("time").data for p in of])
            np.testing.assert_array_equal(patch.data, want)
            for name in ("seed_id", "station", "network"):
                labels = [x for p in of for x in p.get_array(name).to_pylist()]
                assert patch.get_array(name).to_pylist() == labels
            assert patch.get_coord("time") == of[0].get_coord("time")
        assert [len(p.data) for p in spool.concatenate(seed_id=2)] == [2, 2, 2, 2]

    def test_a_fibre(self):
        """The labels of one half before those of the other."""
        data = np.random.default_rng(0).normal(size=(6, 50))
        fibre = seis.Patch.from_timeseries(
            data, start=START, step=0.01, distance=np.arange(6) * 10.0
        )
        near = fibre.select(distance=(0, 20))
        far = fibre.select(distance=(30, None))
        (whole,) = seis.Spool([near, far]).concatenate(distance=None)
        assert whole == fibre

    def test_along_time(self):
        """With the gap between the parts left as it is."""
        parts = [make_patch(start=START + np.timedelta64(s, "h")) for s in (0, 1)]
        (whole,) = seis.Spool(parts).concatenate(time=None)
        for name, axis in (("data", 1), ("time", 0)):
            pieces = [p.data if axis else p.get_array(name) for p in parts]
            got = whole.data if axis else whole.get_array(name)
            np.testing.assert_array_equal(got, np.concatenate(pieces, axis=axis))

    @pytest.mark.parametrize("rate", [100.0, 30.0])
    def test_steps_in_other_terms(self, rate):
        """The times that ObsPy's start and rate give are those of a grid of
        the same start and step, at 30 Hz to a nanosecond."""
        stats = {"station": "A", "channel": "HHZ", "sampling_rate": rate}
        stats["starttime"] = obspy.UTCDateTime(2024, 1, 1)
        a = seis.spool(obspy.Stream([obspy.Trace(np.ones(300), stats)]))[0]
        b = seis.Patch.from_timeseries(
            np.zeros(300), start="2024-01-01", step=1 / rate, channel=["XX.B..HHZ"]
        )
        assert a.get_coord("time")._raw.grid != b.get_coord("time")._raw.grid
        (both,) = seis.Spool([a, b]).concatenate(seed_id=None)
        assert both.get_coord("time") == a.get_coord("time")
        want = np.repeat([1.0, 0.0], 300).reshape(2, 300)
        np.testing.assert_array_equal(both.data, want)

    @pytest.mark.parametrize(
        ("late", "groups"),
        [
            # (in sampling intervals; the patches with the times of which)
            ([0, 0.01], [0, 0]),
            ([0, -0.01], [0, 0]),
            ([0, 0.011], [0, 1]),
            ([0, 0.1], [0, 1]),
            ([0, 0.008, 0.016], [0, 0, 2]),
            ([0.008, 0, 0.016], [0, 0, 0]),
            ([0, 0.016, 0.01], [0, 1, 0]),
        ],
    )
    def test_samples_almost_together(self, late, groups):
        """Join at the times of the first in the spool that is near enough."""
        parts = [
            make_patch(stations=(f"S{k}",), start=START + np.timedelta64(int(x * 1e7)))
            for k, x in enumerate(late)
        ]
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            out = seis.Spool(parts).concatenate(seed_id=None)
        assert len(said) == (len(out) > 1)
        found = {p.get_array("station").to_pylist()[0]: p for p in out}
        assert sorted(found) == [f"S{k}" for k in sorted(set(groups))]
        for first in set(groups):
            of = [k for k, group in enumerate(groups) if group == first]
            patch = found[f"S{first}"]
            assert patch.get_array("station").to_pylist() == [f"S{k}" for k in of]
            assert patch.get_coord("time") == parts[first].get_coord("time")
            want = np.concatenate([parts[k].data for k in of])
            np.testing.assert_array_equal(patch.data, want)

    def test_rates_almost_the_same(self):
        """Join where the last samples lie together too."""
        rates = {"A": 100.0, "B": 100.0004, "C": 100.01, "D": 50.0}
        parts = [
            make_patch(stations=(name,), n=2000, step=1 / rate, start=START)
            for name, rate in rates.items()
        ]
        parts = [
            patch.update_attrs(sample_rate=rate)
            for patch, rate in zip(parts, rates.values(), strict=True)
        ]
        with pytest.warns(sw.MissingWaveformWarning) as said:
            out = seis.Spool(parts).concatenate(seed_id=None)
        assert [patch.shape for patch in out] == [(2, 2000), (1, 2000), (1, 2000)]
        assert out[0].get_coord("time") == parts[0].get_coord("time")
        assert [patch.attrs["sample_rate"] for patch in out] == [100.0, 100.01, 50.0]
        (text,) = (str(warning.message) for warning in said)
        assert "IU.C.00.BHZ (at 100.01 Hz)" in text
        assert "IU.D.00.BHZ (at 50 Hz)" in text

    def test_channels_between_the_samples_of_others(self):
        """Get patches of their own, and are told once with how far they are
        off; those of other times are not."""
        late = np.timedelta64(3, "ms")
        parts = [
            make_patch(stations=(name,), start=START + np.timedelta64(s, "s") + off)
            for s in (0, 1)
            for name, off in (("A", 0), ("B", 0), ("C", late), ("D", -late))
        ]
        with pytest.warns(sw.MissingWaveformWarning) as said:
            out = seis.Spool(parts).concatenate(seed_id=None)
        assert sorted(len(patch.data) for patch in out) == [1, 1, 1, 1, 2, 2]
        (text,) = (str(warning.message) for warning in said)
        assert text.startswith("2 channel(s) in patches of their own, as their samples")
        assert "IU.D.00.BHZ (-3 ms)" in text
        assert "IU.C.00.BHZ (+3 ms)" in text
        # in a unit that shows it
        for late, how in ((150, r"\+150 us"), (2_500, r"\+2.5 ms")):
            start = START + np.timedelta64(late, "us")
            other = make_patch(stations=("E",), start=start)
            with pytest.warns(sw.MissingWaveformWarning, match=rf"BHZ \({how}\)$"):
                seis.Spool([*parts[:2], other]).concatenate(seed_id=None)

    def test_a_small_drift_and_a_small_offset_together(self):
        """Each is within a hundredth of a sample, their sum isn't."""
        a = make_patch(n=1000, stations=("A",))
        late = START + np.timedelta64(60, "us")
        b = make_patch(n=1000, stations=("B",), start=late, step=0.01 + 6e-8)
        with pytest.warns(sw.MissingWaveformWarning, match=r"BHZ \(\+120 us\)$"):
            out = seis.Spool([a, b]).concatenate(seed_id=None)
        assert len(out) == 2

    def test_wrong_use(self):
        with pytest.raises(TypeError, match="concatenate takes one dimension"):
            seis.Spool([make_patch()]).concatenate()
        for wrong in (0, -1):
            with pytest.raises(ValueError, match="seed_id"):
                seis.Spool([make_patch()]).concatenate(seed_id=wrong)
        with pytest.raises(TypeError, match=r"'depth' .* \(seed_id, time\)"):
            seis.Spool([make_patch()]).concatenate(depth=None)
        parts = [make_patch(stations=(x,), data_units=x) for x in ("M", "S")]
        with pytest.raises(ValueError, match="data_units"):
            seis.Spool(parts).concatenate(seed_id=None)
        assert len(seis.Spool().concatenate(seed_id=None)) == 0


class TestFiles:
    @pytest.mark.parametrize("encoding", ["STEIM2", "FLOAT64"])
    def test_miniseed_is_read_as_obspy_reads_it(self, stream, tmp_path, encoding):
        path = tmp_path / "day.mseed"
        for trace in stream:
            trace.data = trace.data.astype("i4" if encoding == "STEIM2" else "f8")
        stream.write(path, "MSEED", encoding=encoding)
        spool = seis.spool(path)
        # one patch for each channel code, its stations along `seed_id`
        assert [p.shape for p in spool] == [(2, 3000)] * 3
        expected = sorted(obspy.read(path), key=lambda tr: tr.id)
        back = sorted(spool.to_obspy(), key=lambda tr: tr.id)
        for a, b in zip(back, expected, strict=True):
            assert a.id == b.id
            assert a.stats.starttime == b.stats.starttime
            assert a.stats.sampling_rate == b.stats.sampling_rate
            np.testing.assert_array_equal(a.data, b.data)
        one = spool.select(station="FUR", channel="EHZ")
        assert len(one) == 1 and one[0].shape == (1, 3000)

    def test_sac_is_read_as_obspy_reads_it(self, stream, tmp_path):
        path = tmp_path / "one.sac"
        stream[0].write(str(path), "SAC")
        (patch,) = seis.spool(str(path))
        (back,) = patch.to_obspy()
        (expected,) = obspy.read(path)
        assert back.id == expected.id
        assert abs(back.stats.starttime - expected.stats.starttime) < 1e-6
        assert back.stats.delta == pytest.approx(expected.stats.delta, rel=1e-7)
        np.testing.assert_array_equal(back.data, expected.data)

    def test_files_join(self, stream, tmp_path):
        trace = stream[0]
        middle = trace.stats.starttime + 10
        paths = [tmp_path / "a.mseed", tmp_path / "b.mseed"]
        trace.slice(endtime=middle - trace.stats.delta).write(paths[0], "MSEED")
        trace.slice(starttime=middle).write(paths[1], "MSEED")
        (patch,) = seis.spool(paths).chunk(time=None)
        np.testing.assert_array_equal(patch.data[0], trace.data)

    @pytest.mark.parametrize(
        "changed", [{"encoding": "STEIM1"}, {"encoding": "STEIM2", "reclen": 4096}]
    )
    def test_files_of_other_settings_join(self, stream, tmp_path, changed):
        trace = stream[0].copy()
        trace.data = trace.data.astype("i4")
        middle = trace.stats.starttime + 10
        paths = [tmp_path / "a.mseed", tmp_path / "b.mseed"]
        before = trace.slice(endtime=middle - trace.stats.delta)
        before.write(paths[0], "MSEED", encoding="STEIM2", reclen=512)
        trace.slice(starttime=middle).write(paths[1], "MSEED", **changed)
        (patch,) = seis.spool(paths).chunk(time=None)
        np.testing.assert_array_equal(patch.data[0], trace.data)

    @pytest.mark.parametrize("rate", [(1, 3), (1, 60), (1000, 3)])
    def test_rates_of_no_decimal(self, stream, tmp_path, rate):
        """The step is the fraction that the rate stands for."""
        path, rate = tmp_path / "odd.mseed", Fraction(*rate)
        trace = stream[1].copy()
        trace.stats.sampling_rate = float(rate)
        trace.write(path, "MSEED", reclen=512)
        (patch,) = seis.spool(path)
        assert patch.get_coord("time").step_exact == 1 / rate
        (back,), (expected,) = patch.to_obspy(), obspy.read(path)
        assert abs(back.stats.endtime.ns - expected.stats.endtime.ns) <= 1000
        np.testing.assert_array_equal(back.data, expected.data)

    def test_samples_are_read_when_used(self, stream, tmp_path):
        path = tmp_path / "day.mseed"
        stream.write(path, "MSEED")
        patch = seis.spool(path)[0]
        assert not patch._raw.is_loaded
        part = patch.select(time=(0, 10), samples=True)
        assert part.data.shape == (2, 10)
        held = patch.load()
        assert held == patch and held._raw.is_loaded

    def test_wrong_files(self, tmp_path):
        with pytest.raises(FileNotFoundError) as error:
            seis.spool(tmp_path / "missing.mseed")
        assert error.value.filename.endswith("missing.mseed")
        with pytest.raises(ValueError, match="is a directory, which goes alone"):
            seis.spool([tmp_path])
        (tmp_path / "text.txt").write_text("not a waveform")
        with pytest.raises(se.FormatError, match=r"text\.txt.*obspy\.read\(path\)"):
            seis.spool(tmp_path / "text.txt")


class TestRecords:
    """The records of one recording are one patch, as ObsPy joins them."""

    @pytest.mark.parametrize("rate", [99.98, 99.98765, 33.3, 18.2, 1024, 30, 100])
    @pytest.mark.parametrize("length", [512, 4096])
    def test_one_recording_is_one_patch(self, tmp_path, rate, length):
        path = tmp_path / "day.mseed"
        counts = [50, 97, 120, 101, 64, 88, 93] * 5
        write_records(path, record_starts(counts, rate), counts, rate, reclen=length)
        (patch,) = assert_reads_as_obspy(path)
        assert patch.shape == (1, sum(counts))
        assert patch.to_obspy()[0].stats.sampling_rate == rate
        assert not seis.spool(path)[0]._raw.is_loaded

    @pytest.mark.parametrize("early", [-1000, 30, 90, 1000])
    def test_a_clock_that_drifts(self, tmp_path, early):
        """
        The labels follow the records where the drift is seen in them.

        Each record starts some microseconds early (late, below zero), and
        ObsPy's last labels are late (early) by the sum of them. Up to a
        fifth of a sample the step is that of the file.
        """
        path = tmp_path / "day.mseed"
        counts = [100] * 50
        starts = record_starts(counts, 100)
        starts = [t - 1000 * early * k for k, t in enumerate(starts)]
        write_records(path, starts, counts, 100)
        drift = -49_000 * early
        seen = abs(drift) > 2_000_000
        (patch,) = assert_reads_as_obspy(path, drift * 4999 / 5000 * seen)
        time = patch.get_coord("time")
        step = Fraction(1, 100) + Fraction(drift * seen, 5000 * 10**9)
        assert time.step_exact == step and patch.attrs["sample_rate"] == 100
        firsts = time.values[::100].astype("i8")
        assert abs(firsts - starts).max() <= (abs(early) * 1000 if seen else 2_000_000)

    def test_components_that_drift_stay_together(self, tmp_path):
        """One clock gives one step, whatever the lengths of the records."""
        path = tmp_path / "day.mseed"
        for channel, length in (("HHZ", 60), ("HHN", 75), ("HHE", 100)):
            counts = [length] * (6000 // length)
            starts = record_starts(counts, 100)
            # (the clock gains 0.1 ms a second)
            starts = [t - (t - starts[0]) // 10_000_000 * 1000 for t in starts]
            write_records(path, starts, counts, 100, channel=channel)
        spool = seis.spool(path)
        assert len(spool) == 3
        assert len({p.coords["time"].step_exact for p in spool}) == 1
        rates = [trace.stats.sampling_rate for trace in spool.to_obspy()]
        # (the last record's own drift, of a second in 60, is not seen)
        np.testing.assert_allclose(rates, 100.01, rtol=0, atol=0.01 / 60)
        assert _lanes.lanes(spool).common([0, 1, 2]) == ([0, 0, 0], 6000)

    @pytest.mark.parametrize("off", [-0.5, -0.49, -0.1, 0.1, 0.49, 0.5])
    def test_up_to_half_a_sample_joins(self, tmp_path, off):
        path = tmp_path / "day.mseed"
        starts = np.array(record_starts([100] * 4, 100))
        starts[2:] += round(off * 1e7)
        write_records(path, starts, [100] * 4, 100)
        late = off * 1e7 * 399 / 400 if abs(off) > 0.2 else 0
        assert len(assert_reads_as_obspy(path, late)) == 1

    @pytest.mark.parametrize("off", [-150, -3, -1, -0.51, 0.51, 1, 1.4, 20])
    def test_gaps_and_overlaps_stay(self, tmp_path, off):
        """With every sample, where `chunk` keeps those of an overlap once."""
        path = tmp_path / "day.mseed"
        starts = np.array(record_starts([100] * 4, 100))
        starts[2:] += round(off * 1e7)
        write_records(path, starts, [100] * 4, 100)
        spool = assert_reads_as_obspy(path)
        assert [p.shape for p in spool] == [(1, 200)] * 2

    def test_the_nearest_of_two_recordings_goes_on(self, tmp_path):
        path = tmp_path / "day.mseed"
        starts = np.array(record_starts([100] * 2, 100))
        write_records(path, starts[:1], [100], 100)
        starts += [4_000_000, 4_010_000]
        write_records(path, starts, [100] * 2, 100, first=100)
        spool = assert_reads_as_obspy(path)
        assert [p.shape[1] for p in spool] == [100, 200]

    @pytest.mark.parametrize("later", [0, 3, 5, 6])
    def test_windows_that_overlap(self, tmp_path, later):
        """Each with its own samples, by their order in the file."""
        path = tmp_path / "day.mseed"
        counts = [100] * 6
        starts = record_starts([100] * 12)
        write_records(path, starts[:6], counts)
        write_records(path, starts[later:][:6], counts, first=10_000)
        spool = assert_reads_as_obspy(path)
        assert sum(p.size for p in spool) == 1200

    def test_stations(self, tmp_path):
        """Those whose records go side by side share a patch, others not."""
        path = tmp_path / "day.mseed"
        counts = [100, 70, 90] * 4
        for station, late in (("ABC", 0), ("DEF", 0), ("GHI", 3_000)):
            starts = [t + late for t in record_starts(counts)]
            write_records(path, starts, counts, station=station)
        spool = assert_reads_as_obspy(path)
        stations = [p.get_array("station").to_pylist() for p in spool]
        assert stations == [["ABC", "DEF"], ["GHI"]]

    def test_a_station_that_stops(self, tmp_path):
        """The other one goes on through the patch the two share."""
        path = tmp_path / "day.mseed"
        counts = [100] * 6
        starts = record_starts(counts)
        write_records(path, starts, counts, station="ABC")
        write_records(path, starts[:2], counts[:2], station="DEFGH")
        write_records(path, starts[4:], counts[4:], station="DEFGH")
        spool = assert_reads_as_obspy(path)
        assert sorted(p.shape for p in spool) == [(1, 200), (1, 200), (1, 600)]

    def test_records_out_of_order(self, tmp_path):
        """One patch, in order of time, where ObsPy has a trace for each run."""
        path = tmp_path / "day.mseed"
        counts = [100] * 6
        starts = record_starts(counts)
        order = [3, 4, 5, 0, 1, 2]
        write_records(path, [starts[k] for k in order], counts)
        assert len(obspy.read(path)) == 2
        (patch,) = seis.spool(path)
        np.testing.assert_array_equal(
            patch.data[0], np.r_[np.arange(300, 600), np.arange(300)]
        )

    @pytest.mark.parametrize("changed", [{"encoding": "STEIM1"}, {"reclen": 4096}])
    def test_a_digitizer_set_anew(self, tmp_path, changed):
        path = tmp_path / "day.mseed"
        counts = [100] * 6
        starts = record_starts(counts)
        write_records(path, starts[:3], counts[:3])
        write_records(path, starts[3:], counts[3:], first=300, **changed)
        (patch,) = assert_reads_as_obspy(path)
        np.testing.assert_array_equal(patch.data[0], np.arange(600))
        assert patch.get_array("station").to_pylist() == ["ABC"]

    def test_samples_of_another_dtype_stay_apart(self, tmp_path):
        path = tmp_path / "day.mseed"
        counts = [100] * 6
        starts = record_starts(counts)
        write_records(path, starts[:3], counts[:3])
        write_records(path, starts[3:], counts[3:], dtype="f4", encoding="FLOAT32")
        spool = assert_reads_as_obspy(path)
        assert [p.dtype for p in spool] == ["i4", "f4"]

    def test_files_stay_apart(self, tmp_path):
        paths = [tmp_path / "a.mseed", tmp_path / "b.mseed"]
        counts = [100] * 6
        starts = record_starts(counts)
        write_records(paths[0], starts[:3], counts[:3])
        write_records(paths[1], starts[3:], counts[3:])
        assert [p.shape for p in seis.spool(paths)] == [(1, 300)] * 2


class TestSpoolOf:
    def test_objects(self, stream):
        patch = make_patch()
        spool = seis.Spool([patch])
        assert seis.spool(spool) is spool
        assert list(seis.spool(patch)) == [patch]
        assert len(seis.spool([patch, stream, spool])) == 1 + len(stream)
        assert len(seis.spool(stream[0])) == 1
        assert len(seis.spool([])) == 0
        for wrong in (3, b"x", [3]):
            with pytest.raises(TypeError, match="cannot make a spool"):
                seis.spool(wrong)
