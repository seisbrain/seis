"""`seis.core._lanes`: waveforms as the bindings take them."""

from __future__ import annotations

import itertools
import weakref
from fractions import Fraction
from functools import partial
from types import SimpleNamespace

import numpy as np
import obspy
import pandas as pd
import pytest
from shared import in_parts_of, source_example

import seis
from seis import source
from seis.core import _lanes

START = obspy.UTCDateTime("2024-01-01T00:00:00.123456")
NS = 10**9


def trace(data, rate=100.0, start=START, code="XX.A..HHZ"):
    network, station, location, channel = code.split(".")
    header = dict(network=network, station=station, location=location, channel=channel)
    return obspy.Trace(data, header | dict(sampling_rate=rate, starttime=start))


def noise(n, seed=0, dtype=np.float64):
    return (np.random.default_rng(seed).normal(size=n) * 1000).astype(dtype)


def gappy():
    """A record with two gaps, one whose mask hides nothing, and one whose
    samples are all masked."""
    mask = np.zeros(900, dtype=bool)
    mask[200:250] = mask[600:601] = True
    return [
        trace(np.ma.masked_array(noise(900), mask=mask)),
        trace(np.ma.masked_array(noise(50), mask=False), code="XX.B..HHZ"),
        trace(np.ma.masked_array(noise(20), mask=True), code="XX.C..HHZ"),
    ]


def overlapping():
    return [trace(noise(500, k), start=START + 3.003 * k) for k in range(3)]


def odd_rates():
    rates = (99.98, 33.3, 1 / 3, 1024.0, 93.0, 250.0000001, 18.2)
    return [
        trace(noise(5000, k), rate, START + k * 1e-3, f"XX.R{k}.10.BHN")
        for k, rate in enumerate(rates)
    ]


def network(n=40, dtype=np.float64):
    """One component of many stations over one window."""
    codes = [f"XX.S{k:03d}..HHE" for k in range(n)]
    return [trace(noise(300, k, dtype), code=c) for k, c in enumerate(codes)]


STREAMS = {
    "example": lambda: list(source_example(n_events=2, n_stations=4).stream),
    "counts": lambda: list(obspy.read()) + network(3, np.int32),
    "float32": lambda: network(3, np.float32),
    "big-endian": lambda: network(2, ">f4") + network(2, ">i4"),
    "gaps": gappy,
    "overlaps": overlapping,
    "odd rates": odd_rates,
    "before 1970": lambda: [trace(noise(99), 33.3, obspy.UTCDateTime(1957, 3, 9))],
    "ends": lambda: [
        trace(np.zeros(0)),
        trace(np.array([5.0])),
        trace(np.array([1.0, np.nan])),
    ],
    "none": list,
}

FUNCTIONS = {
    "peaks": source.peak_ground_motion,
    "clipped": lambda st: source.clipped_traces(st, clip_samples=2),
}


@pytest.fixture(params=STREAMS)
def stream(request):
    return obspy.Stream(STREAMS[request.param]())


def same_rows(got, want, patch) -> None:
    """The same table, each row with its place ``patch``."""
    assert got["patch"].tolist() == list(patch)
    pd.testing.assert_frame_equal(
        got.assign(patch=want["patch"]), want, check_exact=True
    )


@pytest.mark.parametrize("name", FUNCTIONS)
class TestSameTable:
    """A function gives one table for a stream, its spool and its patch."""

    def test_stream_and_spool(self, stream, name):
        function = FUNCTIONS[name]
        table = function(stream)
        # (a patch refuses masked samples; ObsPy splits them in a stream)
        spool = seis.spool(stream.split())
        same_rows(function(spool), table, range(len(spool)))
        same_rows(function(list(spool)), table, range(len(spool)))

    @pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32])
    def test_a_patch_of_many_channels(self, name, dtype):
        function, stream = FUNCTIONS[name], obspy.Stream(network(dtype=dtype))
        table = function(stream)
        patch = seis.Patch.from_obspy(stream)
        assert patch.shape == (40, 300)
        for given in (patch, patch.transpose("time", "seed_id")):
            same_rows(function(given), table, [0] * 40)

    def test_files(self, name, tmp_path):
        """The records of a file, several stations in a patch."""
        function, path = FUNCTIONS[name], tmp_path / "a.mseed"
        obspy.Stream(network(5, np.int32)).write(path, "MSEED")
        same_rows(function(path), function(obspy.read(path)), [0] * 5)

    def test_in_parts(self, name, monkeypatch):
        function, stream = FUNCTIONS[name], network()
        table = function(stream)
        count = in_parts_of(1000, monkeypatch)
        pd.testing.assert_frame_equal(function(stream), table, check_exact=True)
        # (`clipped_traces()` still takes all at once)
        assert len(count) > 1 or name == "clipped"


@pytest.mark.parametrize("rate", [99.98, 33.3, 18.2])
def test_a_recording_in_a_file_is_one_lane(rate, tmp_path):
    """Records whose starts are written to the microsecond join, as they do
    in ObsPy, so a flat top is not cut into records of few samples."""
    x = noise(20_000, dtype=np.int32)
    x[9_990:10_030] = 8388607
    path = tmp_path / "a.mseed"
    obspy.Stream([trace(x, rate)]).write(path, "MSEED", reclen=512)
    table = source.clipped_traces(path)
    assert table[["flat_samples", "clipped"]].to_numpy().tolist() == [[40, True]]
    for function in FUNCTIONS.values():
        (got,), (want,) = (
            function(w).to_dict("records") for w in (path, obspy.read(path))
        )
        # (the file's times are whole microseconds, and ObsPy's rate is rounded)
        times = {
            name for name, value in want.items() if isinstance(value, pd.Timestamp)
        }
        assert all(abs(got[n] - want[n]) < pd.Timedelta("1us") for n in times)
        assert all(got[n] == want[n] for n in want.keys() - times)


def test_columns(stream):
    """Starts, rates, lengths and codes are those of the traces."""
    traces = list(stream.split())
    lanes = _lanes.lanes(stream)
    assert len(lanes) == len(traces)
    assert lanes.ids == [tr.id for tr in traces]
    assert lanes.start.tolist() == [tr.stats.starttime.ns for tr in traces]
    assert lanes.rate.tolist() == [tr.stats.sampling_rate for tr in traces]
    assert lanes.npts.tolist() == [tr.stats.npts for tr in traces]
    ends = np.array([tr.stats.endtime.ns for tr in traces], dtype=np.int64)
    assert (np.abs(lanes.end - ends) <= 1).all()  # (ObsPy's is a rounded float)
    for k, tr in enumerate(traces):
        np.testing.assert_array_equal(lanes.samples(k), tr.data)
        np.testing.assert_array_equal(lanes.data[k], tr.data)


def test_the_stream_stays_as_it_was():
    """ObsPy's `split()` writes to the history of what it splits."""
    stream = obspy.Stream([*gappy(), trace(noise(9))])
    _lanes.lanes(stream)
    assert not any("processing" in tr.stats for tr in stream)
    assert all(np.ma.isMaskedArray(tr.data) for tr in stream[:3])


def test_iterators():
    """Traces that come one by one, or as the values of a dict, are split
    too."""
    for given in (iter(gappy()), dict(enumerate(gappy())).values()):
        assert _lanes.lanes(given).npts.tolist() == [200, 350, 299, 50]
    patches = iter(seis.spool(network(2)))
    assert _lanes.lanes(patches).station.tolist() == ["S000", "S001"]


def test_bools():
    """A trigger's samples are 0 and 1."""
    on = noise(50) > 0.5
    for given in (trace(on), [trace(on), trace(on[:20])]):
        np.testing.assert_array_equal(_lanes.lanes(given).samples(0), on)
    patch = seis.Patch.from_obspy(obspy.Stream([trace(on), trace(~on)]))
    np.testing.assert_array_equal(patch.data, [on, ~on])


def test_random_rates_come_back():
    rng = np.random.default_rng(5)
    rates = np.concatenate(
        [10 ** rng.uniform(-3, 5, 300), 1 / rng.integers(1, 999, 99)]
    )
    traces = [trace(np.zeros(3), rate) for rate in rates.tolist()]
    lanes = _lanes.lanes(traces)
    assert lanes.rate.tolist() == [tr.stats.sampling_rate for tr in traces]


def test_times():
    """Times are the labels of the patch, also far into a record."""
    coord = seis.get_coord(start="2024-01-01", step=Fraction(50, 4999), shape=10**7)
    data = np.broadcast_to(np.zeros(1), (1, 10**7))
    patch = seis.Patch(data, {"time": coord}, ("channel", "time"))
    lanes = _lanes.lanes([patch, patch.update_attrs(tag="another")])
    index = np.array([0, 1, 4999, 8_765_432, 10**7 - 1])
    labels = patch.get_array("time")
    np.testing.assert_array_equal(lanes.times(index, np.ones(5, int)), labels[index])
    assert lanes.end[0] == labels[-1].astype(np.int64)
    out = lanes.times([3, -1])
    assert out[0] == labels[3] and np.isnat(out[1])


class TestSamples:
    def test_no_copy(self):
        """C-contiguous float64 samples are read where they lie."""
        block = noise(1200).reshape(4, 300)
        coords = {"time": seis.get_coord(start="2024-01-01", step=0.01, shape=300)}
        patch = seis.Patch(block, coords, ("channel", "time"))
        other = patch.update_attrs(tag="another")
        lanes = _lanes.lanes(patch)
        assert lanes.data.shape == (4, 300) and np.shares_memory(lanes.data, block)
        assert np.shares_memory(lanes.samples(2), block[2])
        assert not lanes.samples(2).flags.writeable
        for data in (lanes.take([2, 0]).data, _lanes.lanes([patch, other]).data):
            assert isinstance(data, list)
            assert all(np.shares_memory(x, block) for x in data)

    def test_others_are_converted(self):
        for dtype in (np.int16, np.float32):
            data = _lanes.lanes(network(2, dtype)).data
            assert [x.dtype for x in data] == [np.float64] * 2
        patch = seis.Patch.from_obspy(obspy.Stream(network(3)))
        turned = _lanes.lanes(patch.transpose("time", "seed_id"))
        assert turned.data.flags.c_contiguous
        np.testing.assert_array_equal(turned.data, patch.data)
        assert np.shares_memory(turned.samples(1), patch.data)

    def test_files_are_read_when_samples_are(self, tmp_path):
        path = tmp_path / "a.mseed"
        obspy.Stream(network(2, np.int32) + overlapping()).write(path, "MSEED")
        spool = seis.spool(path)
        lanes = _lanes.lanes(spool)
        assert len(lanes) == 5
        assert not lanes._blocks
        lanes.take(lanes.by_station["XX", "S001"]).data  # noqa: B018
        assert len(lanes._blocks) == 1 and len(spool) > 1


class TestParts:
    @pytest.fixture(autouse=True)
    def small(self, monkeypatch):
        monkeypatch.setattr(_lanes, "PART", 1000)
        monkeypatch.setattr(_lanes, "LARGE_PART", 1000)

    def cable(self, dims=("channel", "time"), first=None, codes=True):
        rows, npts = 7, 300
        block = noise(rows * npts).reshape(rows, npts)
        if first is not None:
            block[4, 0] = first
        coords = {"time": seis.get_coord(start="2024-01-01", step=0.01, shape=npts)}
        if codes:
            coords["channel"] = ("channel", [f"HH{k}" for k in range(rows)])
        patch = seis.Patch(block, coords, ("channel", "time"))
        return patch.transpose(*dims), block

    def test_every_lane_once(self):
        """At most 1,000 samples in a part, but for a longer lane."""
        sizes = [400, 600, 1, 2500, 0, 999, 1, 1]
        st = [trace(noise(n), code=f"XX.A..{k}HZ") for k, n in enumerate(sizes) if n]
        st.insert(4, trace(np.zeros(0), code="XX.A..4HZ"))
        lanes = _lanes.lanes(st)
        parts = [(first, part.npts.tolist()) for first, part in lanes.parts()]
        assert parts == [
            (0, [400, 600]),
            (2, [1]),
            (3, [2500]),
            (4, [0, 999, 1]),
            (7, [1]),
        ]
        assert not lanes._blocks
        # none: one part, so that a kernel checks its parameters
        assert [len(part) for _, part in _lanes.lanes([]).parts()] == [0]

    def test_lanes_for_the_threads(self, monkeypatch):
        """A part of long lanes has 8 of them, up to 5,000 samples."""
        monkeypatch.setattr(_lanes, "LARGE_PART", 5000)
        for sizes, parts in [
            ([300] * 20, [8, 8, 4]),
            ([800] * 14, [6, 6, 2]),
            ([60] * 40, [16, 16, 8]),
            ([6000, 900, 4100, 1], [1, 2, 1]),
        ]:
            lanes = _lanes.lanes(
                [trace(np.zeros(n), code=f"XX.A..{k}") for k, n in enumerate(sizes)]
            )
            assert [len(part) for _, part in lanes.parts()] == parts

    @pytest.mark.parametrize("dims", [("channel", "time"), ("time", "channel")])
    def test_rows_of_a_large_patch(self, dims):
        """Of a patch of more than a part only the rows of the part are
        read, without a copy where it is in memory."""
        patch, block = self.cable(dims=dims)
        lanes = _lanes.lanes(patch)
        at = 0
        for first, part in lanes.parts():
            assert first == at
            rows = part.data
            at += len(rows)
            np.testing.assert_array_equal(rows, block[first:at])
            assert np.shares_memory(part.samples(0), block)
            [(start, held)] = lanes._blocks.values()
            assert (start, held.shape) == (first, (len(part), 300))
        assert at == 7 and not lanes._blocks
        # any rows, in any order; all of them in one array
        np.testing.assert_array_equal(lanes.take([5, 2]).data, block[[5, 2]])
        np.testing.assert_array_equal(lanes.take([6]).data, block[[6]])
        np.testing.assert_array_equal(lanes.take([6, 0]).samples(0), block[6])
        assert lanes.data.shape == (7, 300)

    def test_files_are_let_go(self, tmp_path):
        path = tmp_path / "a.mseed"
        obspy.Stream(network(9, np.int32)).write(path, "MSEED")
        lanes = _lanes.lanes(path)
        assert lanes.npts.sum() == 2700
        for _, part in lanes.parts():
            part.data  # noqa: B018
            # (the patches, read whole, at both ends of a part)
            assert sum(block.size for _, block in lanes._blocks.values()) <= 1800
        assert not lanes._blocks

    def test_columns(self):
        """`in_parts()` gives the rows of one call, `at_picks()` those of
        the picks in their order."""
        patch, block = self.cable()
        lanes = _lanes.lanes(patch)
        out = lanes.in_parts(lambda x, rates: {"top": np.max(x, axis=1), "rate": rates})
        np.testing.assert_array_equal(out["top"], block.max(axis=1))
        np.testing.assert_array_equal(out["rate"], np.full(7, 100.0))
        # (two rows for the first lane of a part, none for the others)
        out = lanes.in_parts(lambda x, _: {"trace": np.zeros(2, int)})
        assert out["trace"].tolist() == [0, 0, 3, 3, 6, 6]
        lane, at = np.array([6, 0, 3, 3, 0]), np.array([1, 2, 3, 4, 5])
        got = lanes.at_picks(
            lambda x, rates, on, picks: {
                "value": np.array([x[k][i] for k, i in zip(on, at[picks], strict=True)])
            },
            lane,
        )
        np.testing.assert_array_equal(got["value"], block[lane, at])

    def test_errors_name_the_trace(self):
        def kernel(data, rates, text="trace 1: no"):
            if 13.0 in [row[0] for row in data]:
                raise ValueError(text)
            return {"n": rates}

        lanes = _lanes.lanes(self.cable(first=13.0)[0])
        with pytest.raises(ValueError, match=r"^trace \.\.\.HH4: no$"):
            lanes.in_parts(kernel)
        with pytest.raises(ValueError, match=r"^parameter x: no$"):
            lanes.in_parts(partial(kernel, text="parameter x: no"))
        with pytest.raises(ValueError, match=r"^trace \.\.\.HH4: no$"):
            lanes.at_picks(lambda x, rates, *_: kernel(x, rates), [6, 4])
        # without codes: the row
        patch, _ = self.cable(first=13.0, codes=False)
        lanes = _lanes.lanes([patch, patch.update_attrs(tag="another")])
        with pytest.raises(ValueError, match=r"^row 4 of patch 1: no$"):
            lanes.take([7, 8, 9, 10, 11]).in_parts(kernel)

    def test_parts_without_picks_are_not_read(self):
        patch, _ = self.cable()
        lanes, called = _lanes.lanes(patch), []

        def kernel(data, rates, on, picks):
            called.append((len(data), on.tolist(), picks.tolist()))
            return {"lane": on}

        lanes.at_picks(kernel, [4])
        assert called == [(3, [1], [0])]
        called.clear()
        lanes.at_picks(kernel, [])  # (once, to check its parameters)
        assert called == [(3, [], [])]

    @pytest.mark.parametrize("dim", ["samples", "self"])
    def test_any_name_of_a_dimension(self, dim):
        block = noise(2100).reshape(7, 300)
        coords = {"time": seis.get_coord(start="2024-01-01", step=0.01, shape=300)}
        lanes = _lanes.lanes(seis.Patch(block, coords, (dim, "time")))
        for first, part in lanes.parts():
            np.testing.assert_array_equal(part.data, block[first : first + len(part)])

    def test_one_block_of_a_patch_at_a_time(self, monkeypatch):
        """What was read of a patch is let go before more of it is."""
        lanes = _lanes.lanes(self.cable()[0])
        held = []

        def of(raw):
            assert all(block() is None for block in held)
            return seis.Patch._of(raw)

        monkeypatch.setattr(_lanes, "Patch", SimpleNamespace(_of=of))
        for k in (0, 5, 2):
            lanes.take([k]).samples(0)
            held.append(weakref.ref(lanes._blocks[0][1]))

    def test_a_block_that_fails(self, monkeypatch):
        """What a step made is let go with the next patch, also where making
        the samples of it failed."""
        monkeypatch.setattr(_lanes, "PART", 20)
        blocks = [noise(60).reshape(3, 20) for _ in range(2)]
        codes = ["XX.A..HHZ", "XX.A..HHN", "XX.A..HHE"]
        patches = [
            seis.Patch.from_timeseries(x, start=day, step=1.0, channel=codes)
            for x, day in zip(blocks, ["2024-01-01", "2024-01-02"], strict=True)
        ]
        lanes = _lanes.lanes(seis.spool(patches).demean())
        lanes.take(np.array([0])).samples(0)
        with monkeypatch.context() as patched:
            patched.setattr(_lanes, "_rows", lambda *_: 1 / 0)
            with pytest.raises(ZeroDivisionError):
                lanes.take(np.array([0, 2])).samples(1)
        lanes.samples(3)
        assert set(lanes._computed) == {1}


class TestCodes:
    def test_other_patches(self):
        """Codes are coordinates along the other dimension, else attrs, as
        `Patch.to_obspy()` reads them."""
        coords = {"time": seis.get_coord(start="2024-01-01", step=0.01, shape=9)}
        attrs = {"station": "A", "channel": "HHZ", "network": 7, "location": 0}
        one = seis.Patch(np.zeros(9), coords, ("time",), attrs)
        cable = seis.Patch(np.zeros((9, 2)), coords, ("time", "distance"))
        lanes = _lanes.lanes([one, cable])
        assert lanes.ids == ["7.A.0.HHZ", "...", "..."]
        assert lanes.ids == [tr.id for tr in seis.Spool([one, cable]).to_obspy()]
        assert lanes.patch.tolist() == [0, 1, 1] and lanes.row.tolist() == [0, 0, 1]

    def patch(self, rows=3, **more):
        """A patch of channels with other coordinates and attrs."""
        time = seis.get_coord(start="2024-01-01", step=0.01, shape=9)
        coords = {"time": time} | {k: v for k, v in more.items() if k != "attrs"}
        dims, shape = ("channel", "time"), (rows, 9)
        if not rows:
            dims, shape = dims[1:], shape[1:]
        return seis.Patch(np.zeros(shape), coords, dims, more.get("attrs"))

    def ids(self, patch) -> list[str]:
        ids = _lanes.lanes(patch).ids
        assert ids == [tr.id for tr in patch.to_obspy()]
        return ids

    @pytest.mark.parametrize("rows", [0, 3])
    @pytest.mark.parametrize("labels", [[], ["A"], ["A", "B"]])
    def test_codes_along_no_dimension(self, labels, rows):
        """One is the code of every channel, others name none."""
        patch = self.patch(rows, station=((), np.array(labels, dtype="U1")))
        code = "A" if len(labels) == 1 else ""
        assert self.ids(patch) == [f".{code}.."] * max(rows, 1)

    def test_numbered_stations(self):
        for dtype in (np.int64, np.int32, np.uint8):
            labels = ("channel", np.array([1, 2, 30], dtype=dtype))
            assert self.ids(self.patch(station=labels)) == [".1..", ".2..", ".30.."]
        one = self.patch(1, station=("channel", np.array([7])))
        assert self.ids(one) == [".7.."]
        # before an attr, which is for every channel
        patch = self.patch(
            station=("channel", [1, 2, 3]), attrs={"station": "A", "network": 4}
        )
        assert self.ids(patch) == ["4.1..", "4.2..", "4.3.."]

    def test_the_channel_dimension(self):
        """Its text labels are channel codes, its numbers positions."""
        codes = ["HHZ", "HHN", "HHE"]
        assert self.ids(self.patch(channel=codes)) == ["...HHZ", "...HHN", "...HHE"]
        assert self.ids(self.patch(channel=[0, 1, 2])) == ["..."] * 3

    def test_ids_alone(self):
        """A patch labelled by ``seed_id`` alone has the codes in it."""
        ids = ["XX.A..HHZ", ".B.10.", "YY.C..EHN"]
        assert self.ids(self.patch(seed_id=("channel", ids))) == ids
        for rows in (0, 1, 3):
            one = self.patch(rows, seed_id=((), ids[:1]))
            assert self.ids(one) == ids[:1] * max(rows, 1)
        # but not beside a code, nor from labels that are something else
        beside = self.patch(seed_id=("channel", ids), attrs={"network": "ZZ"})
        assert self.ids(beside) == ["ZZ..."] * 3
        for labels in (list("abc"), [*ids[:2], "XX.C.HHZ"], [1.0, 2.0, 3.0]):
            other = self.patch(seed_id=("channel", labels))
            assert self.ids(other) == ["..."] * 3
        for rows in (0, 2, 3):  # (several along no dimension name none)
            several = self.patch(rows, seed_id=((), ids[:2]))
            assert self.ids(several) == ["..."] * max(rows, 1)

    @pytest.mark.parametrize(
        "more",
        [
            {"station": ("channel", [1.0, 2.0, 3.0])},
            {"station": ("channel", [True, False, True])},
            {"station": ((), np.array([1.5]))},
            {"attrs": {"station": 10.0}},
            {"attrs": {"station": True}},
        ],
    )
    def test_no_codes(self, more):
        """What is no code is refused by name, not left out."""
        patch = self.patch(**more)
        for call in (patch.to_obspy, lambda: _lanes.lanes(patch)):
            with pytest.raises(ValueError, match="station is neither text nor an int"):
                call()

    def test_codes_along_time(self):
        patch = self.patch(station=("time", list("ABCDEFGHI")))
        for call in (patch.to_obspy, lambda: _lanes.lanes(patch)):
            with pytest.raises(ValueError, match="its station lies along time"):
                call()

    def test_by_channel(self):
        """The lanes of the same codes, but not two rows of one patch; those
        without codes alone."""
        station = ("channel", ["A", "A", "B"])
        twice = self.patch(station=station, attrs={"channel": "HHZ"})
        later = twice.update_attrs(tag="later")  # (a spool drops a double)
        lanes = _lanes.lanes([twice, self.patch(2), later, self.patch(2)])
        assert lanes.by_channel == [[0, 5], [1, 6], [2, 7], [3], [4], [8], [9]]
        traces = [trace(noise(9), code=c) for c in ("XX.A..HHZ", "XX.A..HHN")] * 2
        assert _lanes.lanes(traces).by_channel == [[0, 2], [1, 3]]

    def test_check_codes(self):
        """Records of one channel share their codes; channels of one patch
        must not where a pick or a result names them by codes."""
        time = seis.get_coord(start="2024-01-01", step=0.01, shape=9)
        coords = {"time": time, "station": (("channel",), ["A", "B", "B"])}
        patch = seis.Patch(noise(27).reshape(3, 9), coords, ("channel", "time"))
        lanes = _lanes.lanes([patch, patch.select(channel=(0, 1), samples=True)])
        assert lanes.ids == [".A..", ".B..", ".B..", ".A.."]
        lanes.check_codes([0, 3])
        lanes.check_codes([])
        for k in (1, 2):
            with pytest.raises(ValueError, match=r"have the codes \.B\.\., which"):
                lanes.check_codes([0, k])

    def test_groups(self):
        codes = [
            "XX.A.00.HHZ",
            "XX.B..HHZ",
            "XX.A.00.HHn",
            "XX.A.10.HHZ",
            "XX.A.00.HHZ",
        ]
        lanes = _lanes.lanes([trace(noise(9), code=code) for code in codes])
        assert lanes.by_station == {("XX", "A"): [0, 2, 3, 4], ("XX", "B"): [1]}
        assert lanes.by_instrument == {
            ("XX", "A", "00", "HH"): {"Z": [0, 4], "N": [2]},
            ("XX", "B", "", "HH"): {"Z": [1]},
            ("XX", "A", "10", "HH"): {"Z": [3]},
        }
        rows = lanes.codes([3, 3])
        assert list(rows) == ["network", "station", "location", "channel"]
        assert rows["location"].tolist() == ["10", "10"]


class TestChoice:
    def test_find(self):
        """The lane a pick is in farthest from its ends."""
        at = lambda s: (START + s).ns  # noqa: E731
        lanes = _lanes.lanes(
            [*overlapping(), trace(noise(500), code="XX.A.10.HHZ", start=START - 9)]
        )
        for seconds, best in ((1.0, 0), (3.5, 0), (4.9, 1), (10.9, 2)):
            lane, index = lanes.find(("XX", "A", "", "HH", at(seconds)), "Z")
            assert lane == best
            first = (lanes.start[best] - START.ns) / NS
            assert index == pytest.approx((seconds - first) * 100, abs=1e-6)
        for pick in [
            ("XX", "A", "", "HHZ", at(20.0)),  # after every lane
            ("XX", "A", "", "BHZ", at(1.0)),  # another band
            ("XX", "B", "", "HHZ", at(1.0)),  # another station
            ("XX", "A", "20", "HHZ", at(1.0)),  # another location
        ]:
            lane, index = lanes.find(pick, "Z")
            assert lane == -1 and np.isnan(index)
        # a pick without a location may be on any, unless it must be empty
        early = ("XX", "A", "", "", at(-8.0))
        assert lanes.find(early, "Z")[0] == 3
        assert lanes.find(early, "Z", exact_location=True)[0] == -1
        assert lanes.find(early, "N")[0] == -1
        # the first of equals
        assert (
            _lanes.lanes([trace(noise(9))] * 2).find(("XX", "A", "", "", at(0)), "Z")[0]
            == 0
        )

    def test_find_the_last_sample(self):
        """Its time can be rounded up, past the exact time of the sample."""
        for rate in (6.0, 1024.0, 99.98, 1 / 3):
            stream = [trace(noise(n), rate) for n in (5, 1000)]
            lanes = _lanes.lanes(stream)
            for k in (0, 1):
                one, last = lanes.take([k]), lanes.npts[k] - 1
                pick = ("XX", "A", "", "HHZ", int(one.end[0]))
                lane, index = one.find(pick, "Z")
                assert lane == 0 and last - 1e-6 < index <= last
                after = (*pick[:4], pick[4] + 2)
                assert one.find(after, "Z")[0] == -1

    def test_covering_without_samples(self):
        """A record without samples contains no time."""
        empty = trace(np.zeros(0))
        lanes = _lanes.lanes([empty, trace(noise(9)), empty, trace(noise(9))])
        at = START.ns, (START.ns, START.ns)
        assert lanes.covering(range(4), *at) == ([1], [])
        assert lanes.covering([0, 2], *at) == ([], [empty.id])

    def test_covering(self):
        """One lane per channel, of those that contain the time the one that
        holds the most of the window, and the channels without one."""
        lanes = _lanes.lanes([*overlapping(), trace(noise(9), code="XX.A..HHN")])
        z, n = lanes.ids[0], lanes.ids[3]
        for seconds, begin, end, chosen in (
            (0.0, 0.0, 9.0, ([0, 3], [])),
            (4.0, 3.5, 4.5, ([0], [n])),  # (the first of equals)
            (4.0, 3.0, 4.5, ([0], [n])),
            (4.0, 3.5, 5.5, ([1], [n])),
            (4.0, 6.0, 9.0, ([1], [n])),  # (a window that begins later)
            (6.0, 5.0, 7.0, ([1], [n])),
            (99, 98, 100, ([], [z, n])),
        ):
            time, *window = ((START + x).ns for x in (seconds, begin, end))
            assert lanes.covering(range(4), time, window) == chosen
        assert lanes.covering([2, 1], START.ns, (0, 0)) == ([], [z])

    def test_covering_by_a_key(self):
        """The first by it, else the fastest, then the one that begins first and
        ends last, whatever their order."""
        whole, late = trace(noise(1000)), trace(noise(700), start=START + 1)
        short, fast = trace(noise(900)), trace(noise(1800), rate=200.0)
        at = (START + 3).ns, ((START + 3).ns, (START + 5).ns)
        for given, npts, latest in (
            ([whole, late, short], 1000, False),
            ([whole, late, short, fast], 1800, False),
            ([whole, late, short, fast], 700, True),
        ):
            for order in itertools.permutations(given):
                lanes = _lanes.lanes([*order])
                start = -lanes.start * latest
                key = (lambda k, start=start: (start[k],)) if latest else None
                ((k,), without) = lanes.covering(range(len(order)), *at, key)
                assert (lanes.npts[k], without) == (npts, [])

    def test_missing_samples(self):
        """A lane with some in the window comes after one without."""
        hole, clean = trace(noise(1000)), trace(noise(800), start=START + 1)
        hole.data[[299, 400, 500]] = np.nan, np.inf, -np.inf
        for order in ([hole, clean], [clean, hole]):
            lanes = _lanes.lanes(order)
            k = order.index(hole)
            assert lanes.missing(k).tolist() == [299, 400, 500]
            assert lanes.finite(k, 0, 9999) == 997 and lanes.finite(k, 600, 9999) == 400
            first = np.array([-5, 299, 300, 400, 999, 2000])
            count = lanes.finite([k, k, k, k, 1 - k, k], first, first + 100)
            assert count.tolist() == [95, 99, 100, 99, 0, 0]
            for seconds, begin, end, chosen in (
                (2.0, 1.0, 2.0, order.index(hole)),  # (equal, and it begins first)
                (3.5, 2.5, 3.5, order.index(clean)),
                (3.5, 0.0, 3.5, order.index(clean)),
                (3.5, 3.0, 3.9, order.index(hole)),
            ):
                time, *window = ((START + x).ns for x in (seconds, begin, end))
                assert lanes.covering([0, 1], time, window) == ([chosen], [])
            # The window around a time, of the farthest from its ends.
            times = [(START + x).ns for x in (3.2, 3.5, 6.0)]
            lane, index = lanes.holding([0, 1], times, (0.1, 0.6))
            assert lane.tolist() == [k, 1 - k, k]
            np.testing.assert_allclose(index, [320, 250, 600], atol=1e-6)
            # (a hole is better than nothing)
            assert lanes.holding([k], times, (0.1, 0.6))[0].tolist() == [k] * 3

    def test_common(self):
        z = trace(noise(500), start=START)
        n = trace(noise(400), start=START + 0.5)
        e = trace(noise(450), start=START + 0.25)
        lanes = _lanes.lanes([z, n, e])
        assert lanes.common([0, 1, 2]) == ([50, 0, 25], 400)
        assert lanes.common([0, 2]) == ([25, 0], 450)
        a, b = z.copy(), z.copy()
        a.stats.starttime += 0.0202  # 2 % of a sample off the grid
        b.stats.starttime += 0.00505  # about halfway
        late, fast = trace(noise(9), start=START + 60), trace(noise(900), 200.0)
        near = trace(noise(500), start=START + 0.02005)  # within 1 %
        empty = trace(np.zeros(0))
        lanes = _lanes.lanes([z, a, b, late, fast, near, empty])
        assert [lanes.common([0, k]) for k in (1, 2, 3, 4, 6)] == [None] * 5
        assert lanes.common([0, 5]) == ([2, 0], 498)
        # rates that differ in their last digits, and lanes on either side
        traces = [z.copy() for _ in range(4)]
        traces[1].stats.sampling_rate = 100.00001
        traces[2].stats.starttime += 0.00008
        traces[3].stats.starttime -= 0.00008
        lanes = _lanes.lanes(traces)
        assert lanes.common([0, 1, 2, 3]) == ([0] * 4, 500)
        assert lanes.common([2, 3]) is None

    def test_common_is_the_nearest_samples(self):
        """It is ObsPy's `slice()` of each to the common span (but for a
        single sample in common: ObsPy may find none, or one a nanosecond
        past the end)."""
        rng = np.random.default_rng(8)
        found = 0
        for rate in (100.0, 99.98, 33.3, 1 / 3, 1e4):
            for _ in range(100):
                off = rng.integers(-60, 60, 2) + rng.choice([0, 0.004, 0.02, 0.3], 2)
                group = [
                    trace(noise(n), rate, START + shift / rate)
                    for n, shift in zip(rng.integers(1, 99, 2), off, strict=True)
                ]
                out = _lanes.lanes(group).common([0, 1])
                start = max(tr.stats.starttime for tr in group)
                end = min(tr.stats.endtime for tr in group)
                count = 0
                if start <= end:
                    cut = [tr.slice(start, end) for tr in group]
                    late, early = (tr.stats.starttime for tr in cut)
                    if abs(late - early) <= 0.01 / rate:
                        count = min(len(tr.data) for tr in cut)
                if count < 2:
                    assert out is None or out[1] == 1
                    continue
                found += 1
                assert out[1] == count
                for tr, like, k in zip(group, cut, out[0], strict=True):
                    np.testing.assert_array_equal(
                        tr.data[k : k + count], like.data[:count]
                    )
        assert found > 50


class TestCut:
    def test_channels_of_a_patch(self):
        """A channel with its own labels; the samples are copies."""
        patch = seis.Patch.from_obspy(obspy.Stream(network(3, np.float32)))
        for given in (patch, patch.transpose("time", "seed_id")):
            out = _lanes.lanes(given).cut(1, 20, 30)
            assert out.dims == given.dims and out.dtype == np.float32
            assert list(out.get_array("station")) == [patch.get_array("station")[1]]
            np.testing.assert_array_equal(np.ravel(out.data), patch.data[1, 20:50])
            assert not np.shares_memory(out.data, patch.data)
            times = patch.get_array("time")[20:50]
            np.testing.assert_array_equal(out.get_array("time"), times)
            assert dict(out.attrs) == dict(given.attrs)

    def test_time_alone(self):
        """The channel it lacks is added, by its id where it has codes; its
        other labels stay."""
        time = seis.get_coord(start="2024-01-01", step=0.01, shape=9)
        coords = {"time": time, "weight": (("time",), np.arange(9.0))}
        patch = seis.Patch(noise(9), coords, ("time",), {"station": "A"})
        out = _lanes.lanes([patch.update_attrs(tag="other"), patch]).cut(1, 2, 3)
        assert out.dims == ("seed_id", "time") and out.shape == (1, 3)
        assert out.get_array("seed_id").to_pylist() == [".A.."]
        assert out.get_array("weight").tolist() == [2.0, 3.0, 4.0]
        assert out.attrs["station"] == "A"
        np.testing.assert_array_equal(out.data, patch.data[None, 2:5])
        bare = seis.Patch(noise(9), coords, ("time",))
        assert _lanes.lanes(bare).cut(0, 2, 3).dims == ("channel", "time")
        numbered = seis.Patch(noise(9), {**coords, "channel": ((), 7)}, ("time",))
        out = _lanes.lanes(numbered).cut(0, 2, 3)
        assert out.dims == ("channel", "time")
        assert out.get_array("channel").tolist() == [7]


def test_coordinate():
    """One value for each lane, where its patch has the coordinate."""
    time = seis.get_coord(start="2024-01-01", step=0.01, shape=9)
    more = {
        "along": (("channel",), [1.0, 2.0]),
        "text": (("channel",), ["a", "b"]),
        "one": ((), 5.0),
        "also_one": ((), ["a"]),
        "two": ((), [1.0, 2.0]),
        "in_time": (("time",), np.arange(9.0)),
    }
    data, dims = noise(18).reshape(2, 9), ("channel", "time")
    patch = seis.Patch(data, {"time": time, **more}, dims)
    lanes = _lanes.lanes([patch, seis.Patch(data, {"time": time}, dims)])
    assert lanes.coordinate("along") == [1.0, 2.0, None, None]
    assert lanes.coordinate("text") == ["a", "b", None, None]
    one = lanes.coordinate("one")
    assert one == [5.0, 5.0, None, None] and np.ndim(one[0]) == 0
    assert lanes.coordinate("also_one") == ["a", "a", None, None]
    for name in ("in_time", "none", "two"):
        assert lanes.coordinate(name) == [None] * 4
    later = lanes.take(np.array([False, True, False, True]))
    assert later.coordinate("along") == [2.0, None]


def test_coordinate_of_correlations():
    """Their source is that of every channel."""
    ids = ["XX.A..HHZ", "XX.B..HHZ", "XX.C..HHZ"]
    records = seis.Patch.from_timeseries(
        noise(27).reshape(3, 9), start="2024-01-01", step=1.0, channel=ids
    )
    lanes = _lanes.lanes(records.correlate(seed_id=ids[1]), lags=True)
    assert lanes.coordinate("source_seed_id") == [ids[1]] * 3
    assert lanes.coordinate("station") == ["A", "B", "C"]
    assert lanes.coordinate("lag_time") == [None] * 3


class TestLike:
    def test_patch(self):
        """A patch gives a patch: its coordinates, and the attrs changed."""
        patch = seis.Patch.from_obspy(obspy.Stream(network(3, np.float32)))
        patch = patch.update_attrs(data_units="m/s", gain=2.0)
        lanes = _lanes.lanes(patch)
        new = [2 * x for x in lanes.data]
        out = lanes.like(new, data_units="m")
        assert isinstance(out, seis.Patch) and out.dims == patch.dims
        assert out.attrs["data_units"] == "m" and out.attrs["gain"] == 2.0
        assert out._raw.same_coords(patch._raw)
        np.testing.assert_array_equal(out.data, new)
        # the samples of one array are not copied
        block = np.zeros((3, 300))
        assert np.shares_memory(lanes.like(block).data, block)
        turned = patch.transpose("time", "seed_id")
        out = _lanes.lanes(turned).like(new)
        assert out.dims == turned.dims and out._raw.same_coords(turned._raw)
        np.testing.assert_array_equal(out.data.T, new)

    def test_records_of_files(self, tmp_path):
        """The attrs of the file stay, but for the id of its samples."""
        path = tmp_path / "a.mseed"
        obspy.Stream(network(2, np.int32)).write(path, "MSEED")
        lanes = _lanes.lanes(path)
        (out,), (patch,) = lanes.like(lanes.data), seis.spool(path)
        assert "data_id" in patch.attrs and "data_id" not in out.attrs
        assert out.attrs["origin_id"] == patch.attrs["origin_id"]
        np.testing.assert_array_equal(out.data, patch.data)

    def test_fewer_channels(self):
        patch = seis.Patch.from_obspy(obspy.Stream(network(4)))
        lanes = _lanes.lanes(patch).take(np.array([False, True, False, True]))
        out = lanes.like(lanes.data)
        assert out.get_array("station").to_pylist() == ["S001", "S003"]
        ids = patch.get_array("seed_id").to_pylist()
        assert out.get_array("seed_id").to_pylist() == [ids[1], ids[3]]
        np.testing.assert_array_equal(out.data, patch.data[[1, 3]])
        none = lanes.take([])
        out = none.like(none.data)
        assert out.shape == (0, 300)
        assert out.get_coord("time") == patch.get_coord("time")

    def test_spool(self):
        """A spool leaves out patches without a lane."""
        coords = {"time": seis.get_coord(start="2024-01-01", step=0.01, shape=300)}
        single = seis.Patch(noise(300), coords, ("time",))
        spool = seis.Spool(
            [
                single,
                *seis.spool(network(2)),
                seis.Patch.from_obspy(obspy.Stream(network(3))),
            ]
        )
        lanes = _lanes.lanes(spool)
        out = lanes.like(lanes.data)
        assert isinstance(out, seis.Spool) and list(out) == list(spool)
        kept = lanes.take([0, 2, 4])
        out = kept.like(kept.data)
        assert [patch.shape for patch in out] == [(300,), (1, 300), (1, 300)]
        assert _lanes.lanes(out).ids == kept.ids

    def test_traces(self):
        """ObsPy's traces give a spool, a patch each."""
        stream = obspy.read()
        for given in (stream, stream[0]):
            lanes = _lanes.lanes(given)
            assert isinstance(out := lanes.like(lanes.data), seis.Spool)
            assert list(out) == list(seis.spool(given))

    def test_a_patch_without_its_lane(self):
        """What is left of a one-dimensional patch has no samples."""
        coords = {"time": seis.get_coord(start="2024-01-01", step=0.01, shape=9)}
        patch = seis.Patch(noise(9), coords, ("time",), {"station": "A"})
        lanes = _lanes.lanes(patch).take([])
        out = lanes.like(lanes.data, data_units="m")
        assert out.shape == (0,) and out.attrs["data_units"] == "m"
        assert out.attrs["station"] == "A"
        again = _lanes.lanes(out)
        assert len(again) == 0 and again.like([]).shape == (0,)

    def test_units_of_the_channels(self):
        """Lanes left out change no position."""
        coords = {
            "time": seis.get_coord(start="2024-01-01", step=0.01, shape=9),
            "distance": seis.get_coord([1.0, 2.0, 4.0], units="km"),
        }
        patch = seis.Patch(np.zeros((3, 9)), coords, ("distance", "time"))
        lanes = _lanes.lanes(patch).take([0, 2])
        distance = lanes.like(lanes.data).get_coord("distance")
        assert distance.units == patch.get_coord("distance").units
        assert distance.values.tolist() == [1.0, 4.0]
        # (units without labels too)
        coords["distance"] = seis.get_coord(shape=3, units="km")
        both = ("distance", "time")
        coords["of both"] = (both, seis.get_coord(shape=(3, 9), units="m"))
        patch = seis.Patch(np.zeros((3, 9)), coords, both)
        out = _lanes.lanes(patch).take([0, 2]).waveforms()
        assert out.get_coord("distance").units == "km"
        assert out.get_coord("of both").units == "m"
        assert out.get_coord("of both").shape == out.shape == (2, 9)

    def test_pieces_of_other_codes_and_times(self):
        """Also where they have the samples of the lane."""
        codes = ["XX.A..HHN", "XX.A..HHE"]
        block = noise(20).reshape(2, 10)
        patch = seis.Patch.from_timeseries(
            block, start="2024-01-01", step=1.0, channel=codes
        )
        lanes = _lanes.lanes(patch)
        for channel, timed in [("HHR", None), (None, (0, 2)), ("HHR", (0, 2))]:
            piece = _lanes.Piece(0, 0, 5, channel=channel, timed=timed)
            out = lanes.pieces([piece])
            np.testing.assert_array_equal(out.data, block[:1, :5])
            made = _lanes.lanes(out)
            assert made.channel.tolist() == [channel or "HHN"]
            assert made.start[0] - lanes.start[0] == (2 * NS if timed else 0)

    def test_pieces_of_ids_alone(self):
        """A new channel code changes the id and none of its other codes."""
        coords = {
            "seed_id": ["XX.A..HHN", "YY.B.10.HHN"],
            "time": seis.get_coord(start="2024-01-01", step=0.01, shape=10),
        }
        for empty in ({}, {"network": ("seed_id", ["", ""])}):
            patch = seis.Patch(
                noise(20).reshape(2, 10), coords | empty, ("seed_id", "time")
            )
            lanes = _lanes.lanes(patch)
            out = lanes.pieces([_lanes.Piece(k, 0, 5, channel="HHR") for k in (0, 1)])
            want = ["XX.A..HHR", "YY.B.10.HHR"]
            assert _lanes.lanes(out).ids == want
            assert out.get_array("seed_id").to_pylist() == want

    def test_used(self):
        """Each lane once, and the place of each choice."""
        patch = seis.Patch(
            np.arange(12.0).reshape(3, 4),
            {"time": seis.get_coord(start="2024-01-01", step=0.01, shape=4)},
            ("channel", "time"),
        )
        lanes, at = _lanes.lanes(patch).used([2, 0, 2])
        assert lanes.row.tolist() == [0, 2] and at.tolist() == [1, 0, 1]
        lanes, at = _lanes.lanes(patch).used([])
        assert len(lanes) == len(at) == 0


class TestRefused:
    def test_patches(self):
        time = seis.get_coord(start="2024-01-01", step=0.01, shape=4)
        cases = {
            r"patch 1: waveforms have time and .* got \(channel, x, time\)": (
                (1, 1, 4),
                {"time": time},
                ("channel", "x", "time"),
            ),
            r"other dimension, got \(channel\)": ((4,), {}, ("channel",)),
            "time has no labels": ((4,), {}, ("time",)),
            "numbers, not times": ((4,), {"time": np.arange(4)}, ("time",)),
            "not evenly spaced": (
                (4,),
                {"time": np.array([0, 1, 5, 6], "M8[s]")},
                ("time",),
            ),
            "do not increase": (
                (4,),
                {"time": np.array([3, 2, 1, 0], "M8[s]")},
                ("time",),
            ),
            "one sample gives no sampling rate": (
                (1,),
                {"time": np.array(["2024-01-01"], "M8[ns]")},
                ("time",),
            ),
        }
        good = seis.Patch(np.zeros(4), {"time": time}, ("time",))
        for match, (shape, coords, dims) in cases.items():
            bad = seis.Patch(np.zeros(shape), coords, dims)
            with pytest.raises(ValueError, match=match):
                _lanes.lanes([good, bad])

    def test_a_patch_without_samples(self):
        """One cut to no samples has no lanes; a trace of none keeps its
        row."""
        patch = seis.Patch.from_obspy(trace(noise(9)))
        none = patch.select(time=("1990-01-01", "1991-01-01"))
        assert none.shape == (1, 0)
        assert _lanes.lanes([none, patch]).patch.tolist() == [1]
        assert len(source.peak_ground_motion(none)) == 0

    def test_others(self):
        with pytest.raises(TypeError, match="cannot make a spool of int"):
            source.peak_ground_motion(3)
        with pytest.raises(FileNotFoundError):
            source.clipped_traces("nowhere.mseed")
