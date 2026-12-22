"""When the steps of a spool compute, and what starts them."""

from __future__ import annotations

import pickle
import re
import subprocess
import sys
import warnings

import numpy as np
import obspy
import pytest
from obspy.core.inventory.response import PolynomialResponseStage
from patch_helpers import START, make_patch

import seis
import seis.warnings as sw
from seis import pick
from seis._patch import _memory, _response
from seis.core import _lanes


def whole(patch) -> dict:
    """The coordinates of a patch, as `seis.Patch` takes them."""
    return {name: (patch.coords.dim_map[name], c) for name, c in patch.coords.items()}


@pytest.fixture
def folder(tmp_path):
    """A miniSEED file of each of three hours."""
    for k in range(3):
        patch = make_patch(2000, ["ANMO"], start=START + np.timedelta64(k, "h"))
        data = np.random.default_rng(k).normal(size=(1, 2000)).astype(np.float32)
        data[:, 1000:1100] *= 20.0
        patch = seis.Patch(data, whole(patch), patch.dims)
        patch.write(tmp_path / f"{k}.mseed", "MSEED")
    return tmp_path


@pytest.fixture
def runs(monkeypatch):
    """An entry for each patch that a response is removed from."""
    runs, removed = [], _response._removed

    def counted(*args, **kwargs):
        runs.append(1)
        return removed(*args, **kwargs)

    monkeypatch.setattr(_response, "_removed", counted)
    return runs


#: Forks while a thread computes the spool that the children compute too; prints
#: how each ended, by the alarm where it waits forever.
FORKS = """
import os, signal, threading, time
import numpy as np, obspy, seis
data = np.random.default_rng(0).normal(size=(12, 1, 500_000))
like = dict(start="2009-08-24T00:20:03", step=0.01, channel="BW.RJOB..EHZ")
spool = seis.Spool(seis.Patch.from_timeseries(x, **like) for x in data)
spool = spool.remove_response(obspy.read_inventory())
spool.load()
stop = threading.Event()
def compute():
    while not stop.is_set():
        spool.load()
thread = threading.Thread(target=compute)
thread.start()
for _ in range(5):
    time.sleep(0.05)
    if not (child := os.fork()):
        signal.alarm(20)
        spool.load()
        os._exit(0)
    print(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), flush=True)
stop.set()
thread.join()
"""


def files(folder) -> seis.Spool:
    return seis.spool(sorted(folder.glob("*.mseed")))


def waits(patch) -> bool:
    return patch._raw.is_pending and not patch._raw.is_loaded


class TestBackend:
    def test_a_spool_is_lazy_and_a_patch_is_not(self, folder):
        patch = make_patch()
        assert patch.backend == "numpy"
        for spool in (files(folder), seis.Spool([patch]), seis.spool(patch)):
            made = (spool, spool[:1], spool.select(network="*"), spool.demean())
            for each in (*made, spool.load(), spool.chunk(time=None)):
                assert each.backend == "lazy" and each[0].backend == "lazy"
        assert waits(seis.Spool([patch]).demean()[0])
        assert not waits(patch.demean())

    def test_numpy_computes_at_the_call(self, folder):
        spool = files(folder).set_backend("numpy")
        inventory = obspy.read_inventory()
        response = seis.Spool([seis.Patch.from_obspy(obspy.read())])
        for made in (
            spool.demean(),
            spool[1:].demean(),
            spool.select(network="*").demean(),
            spool.chunk(time=None).demean(),
            response.set_backend("numpy").remove_response(inventory),
        ):
            assert made.backend == made[0].backend == "numpy"
            assert made[0]._raw.is_loaded
        assert [p.demean() for p in spool] == list(files(folder).demean())

    def test_a_patch_takes_either(self):
        patch = make_patch(n=500)
        lazy = patch.set_backend("lazy").pass_filter(time=(1.0, 10.0))
        assert waits(lazy) and lazy.backend == "lazy"
        now = lazy.set_backend("numpy")  # (what waits goes on waiting)
        assert waits(now) and not waits(now.demean())
        assert lazy == patch.pass_filter(time=(1.0, 10.0))
        loaded = lazy.load()
        assert loaded.backend == "numpy" and not waits(loaded)
        for each in (patch, seis.Spool([patch])):
            with pytest.raises(ValueError, match='backend: "dask" is not one of'):
                each.set_backend("dask")

    def test_pickles_keep_it(self):
        patch = make_patch(n=500)
        for spool in (seis.Spool([patch]), seis.Spool([patch]).set_backend("numpy")):
            for made in (spool, spool[0], spool.demean()[0]):
                again = pickle.loads(pickle.dumps(made))
                assert again == made and again.backend == made.backend


class TestWaiting:
    def test_no_file_is_read_for_a_step(self, folder):
        """Shape, dtype, coordinates and attrs are there without."""
        band = files(folder).detrend("time").pass_filter(time=(1.0, 10.0))
        half = band.decimate(time=2, filter_type=None)
        (folder / "1.mseed").unlink()
        assert [p.shape[1] for p in half] == [1000] * 3
        assert {p.dtype for p in half} == {np.dtype("float32")}
        assert len(half[1].attrs["history"]) == 3
        assert half[2].data.any()
        with pytest.raises((OSError, ValueError), match=r"^detrend: .*1\.mseed") as e:
            half[1].data  # noqa: B018
        # (far from the call that made the step, so the patch is named)
        assert "(patch IU.ANMO.00.BHZ from 2024-01-01T01:00:00" in str(e.value)
        with pytest.raises((OSError, ValueError), match=r"^patch 1: detrend: "):
            half.load()

    def test_a_loop_keeps_no_samples(self, folder):
        band = files(folder).pass_filter(time=(1.0, 10.0))
        for patch in band:
            assert patch.data.any() and patch._raw.is_loaded
        band.write(folder / "out", "MSEED", name="{index}.mseed")
        pick.trigger(band, "classic", sta=0.1, lta=1.0)
        assert all(waits(patch) for patch in band)
        loaded = band.load()
        assert loaded == band and not any(waits(patch) for patch in loaded)
        # (nor does a patch keep what a function reads of its file)
        patch = files(folder)[0]
        pick.trigger(patch, "classic", sta=0.1, lta=1.0)
        assert not patch._raw.is_loaded

    def test_a_folder_write_counts_what_is_read(self, folder, monkeypatch):
        """Not only the few samples that a patch gives."""
        taken = []
        batches = _memory.batches
        monkeypatch.setattr(_memory, "batches", lambda n: taken.extend(n) or batches(n))
        few = files(folder).demean().select(time=(0, 10), samples=True)
        few.write(folder / "few", "MSEED", name="{index}.mseed", file_version=3)
        # (float32 read and computed, and ten samples written)
        assert taken == [2 * 2000 * 4 + 10 * 8] * 3

    def test_arguments_are_refused_at_the_call(self, folder):
        spool = files(folder)
        with pytest.raises(ValueError, match=r"^patch 0: .*filter bounds"):
            spool.pass_filter(time=(1.0, 1000.0))
        with pytest.raises(ValueError, match=r"^patch 0: "):
            spool.demean("distance")

    def test_chunk_comes_first(self, folder):
        band = files(folder).demean()
        with pytest.raises(ValueError, match="chunk the spool first"):
            band.chunk(time=None)
        assert len(band.load().chunk(time=None)) == 3
        mixed = seis.Spool([files(folder)[0], band[1]])
        with pytest.raises(ValueError, match="patch 1 waits"):
            mixed.chunk(time=None)

    @pytest.mark.parametrize("length", [None, 4.0])
    def test_chunk_after_a_selection(self, tmp_path, length):
        """Stations apart are copied when they are used, which is no
        processing step."""
        for k in range(2):
            start = START + np.timedelta64(20 * k, "s")
            patch = make_patch(2000, ["ANMO", "ANTO", "COLA"], start=start)
            data = patch.data.astype(np.float32) + 10_000 * k
            patch = seis.Patch(data, whole(patch), patch.dims)
            patch.write(tmp_path / f"{k}.mseed", "MSEED")
        chosen = files(tmp_path).select(station=["ANMO", "COLA"])
        assert all(waits(patch) for patch in chosen)
        joined = chosen.chunk(time=length)
        want = chosen.load().chunk(time=length)
        assert len(joined) == len(want) == (1 if length is None else 10)
        assert joined.load() == want
        if length:  # (a window reads its own samples, not the file's)
            samples = 2 * 400 * 4
            assert joined[0]._raw.working_bytes <= 5 * samples
        assert len(joined.chunk(time=None)) == 1
        with pytest.raises(ValueError, match="patch 0 waits"):
            chosen.demean().chunk(time=length)

    def test_functions_of_seis_compute(self, folder):
        """The same picks as of patches in memory."""
        band = files(folder).pass_filter(time=(1.0, 10.0))
        options = {"sta": 0.1, "lta": 2.0, "on": 1.5, "off": 0.5}
        made = ["resource_id", "creation_time"]
        lazy, held = (
            pick.trigger(spool, "recursive", **options).drop(columns=made)
            for spool in (band, band.load())
        )
        assert len(lazy) and lazy.equals(held)

    def test_a_patch_is_computed_once_for_all_that_use_it(self, runs):
        """It keeps what its steps make, whatever asks for it first."""
        spool = seis.Spool([seis.Patch.from_obspy(obspy.read())])
        spool = spool.remove_response(obspy.read_inventory())
        uses = [
            lambda patch: pick.trigger(patch, "classic", sta=0.1, lta=1.0),
            pick.filterpicker,
            lambda patch: patch.data,
            lambda patch: patch.demean().data,
            lambda patch: patch.select(time=(0, 9), samples=True).data,
        ]
        for first in range(len(uses)):
            patch = spool[0]
            runs.clear()
            for use in uses[first:] + uses[:first]:
                use(patch)
            assert len(runs) == 1

    def test_what_is_read_in_parts_is_computed_once(self, runs, monkeypatch):
        """A step makes a whole patch, of which functions of seis may read one
        part after the other. Two patches are not held for each other."""
        monkeypatch.setattr(_lanes, "PART", 3000)
        monkeypatch.setattr(_lanes, "PART_LANES", 1)
        # (3 channels of 3000 samples each)
        spool = seis.Spool(seis.Patch.from_obspy(obspy.read()) for _ in range(2))
        spool = spool.remove_response(obspy.read_inventory())
        data = np.concatenate([patch.data for patch in spool.load()])

        def once(read):
            runs.clear()
            for lane, first, samples in read(_lanes.lanes(spool)):
                part = data[lane, first : first + len(samples)]
                np.testing.assert_array_equal(samples, part)
            assert len(runs) == 2

        def pieces(lanes):
            for lane in (1, 3):
                for first in (0, 1000, 2000):
                    yield lane, first, lanes.read([lane], [first], [1000])[0]

        def parts(lanes):
            for first, part in lanes.parts():
                assert len(part) == 1 and len(part._computed) <= 1
                yield first, 0, part.data[0]
            assert not lanes._computed

        def cut(lanes):
            wanted = [_lanes.Piece(k, i, 500) for k in (0, 4) for i in (0, 700, 1400)]
            made = lanes.pieces(wanted)
            for piece, patch in zip(wanted, made, strict=True):
                yield piece.lane, piece.first, np.ravel(patch.data)

        def apart(lanes):  # (rows that are not neighbours)
            wanted = [_lanes.Piece(k, i, 500) for k in (0, 2, 3, 5) for i in (0, 700)]
            places = [(k, i) for k in (0, 3) for i in (0, 700)]
            for (k, first), patch in zip(places, lanes.pieces(wanted), strict=True):
                yield k, first, patch.data[0]
                yield k + 2, first, patch.data[1]

        def beside(lanes):  # (new samples for the first row)
            wanted, new = [], np.zeros(500)
            for k in (0, 3):
                wanted.append(_lanes.Piece(k, 0, 500, new))
                wanted += [_lanes.Piece(k + 1, i, 500) for i in (0, 700)]
            places = [(k, i) for k in (1, 4) for i in (0, 700)]
            for (k, first), patch in zip(places, lanes.pieces(wanted), strict=True):
                yield k, first, patch.data[-1]

        def after(lanes):  # (what was read of both before)
            for k in (0, 3):
                yield k, 0, lanes.samples(k)
            wanted = [_lanes.Piece(k, 0, 500) for k in (1, 4)]
            for piece, patch in zip(wanted, lanes.pieces(wanted), strict=True):
                yield piece.lane, 0, np.ravel(patch.data)

        for read in (pieces, parts, cut, apart, beside, after):
            once(read)

    def test_stretches_hold_one_patch_at_a_time(self, runs, monkeypatch):
        """However many a picker reads at once: a short stretch of each day of
        an archive is little, the days are not."""
        spool = seis.Spool(seis.Patch.from_obspy(obspy.read()) for _ in range(4))
        spool = spool.remove_response(obspy.read_inventory())
        data = np.concatenate([patch.data for patch in spool.load()])
        lane, first = np.repeat(np.arange(12), 2), np.tile([100, 2000], 12)
        count = np.tile([500, 1000], 12)
        lanes = _lanes.lanes(spool).stretches(lane, first, count)
        held, load = [], seis.Patch.load
        monkeypatch.setattr(
            seis.Patch, "load", lambda p: held.append(len(lanes._computed)) or load(p)
        )

        def check(read, skipped):
            for i, samples in enumerate(read):
                begin = lanes.first[i] + skipped[i]
                want = data[3 * lanes.patch[i] + lanes.row[i]][begin:]
                np.testing.assert_array_equal(samples, want[: len(samples)])

        everything, half = np.arange(len(lanes)), lanes.npts // 2
        runs.clear()
        read = lanes.data
        check(read, 0 * half)
        assert len(runs) == 4 and max(held) == 0 and len(lanes._computed) == 1
        assert all(samples.base is None for samples in read)  # (or it holds the patch)
        # Those that go on are held, as the components of one long record.
        lanes._computed.clear()
        runs.clear()
        check(lanes.read(everything, 0 * half, half), 0 * half)
        assert len(lanes._computed) == 4
        check(lanes.read(everything, half, half), half)
        assert len(runs) == 4

    def test_stretches_are_lanes(self):
        """As those of the patches that `pieces()` makes of them."""
        lanes = _lanes.lanes(seis.Patch.from_obspy(obspy.read()))
        wanted = [(2, 10, 50), (0, 10, 50), (1, 0, 3000), (0, 500, 7)]
        got = lanes.stretches(*np.array(wanted).T)
        made = [lanes.pieces([_lanes.Piece(*wanted[k])]) for k in (2, 1, 0, 3)]
        want = _lanes.lanes(seis.Spool(made))
        for name in ("network", "channel", "start", "end", "npts", "rate", "speed"):
            np.testing.assert_array_equal(getattr(got, name), getattr(want, name))
        assert got.dtype.tolist() == want.dtype.tolist() and got.ids == want.ids
        last = got.times(got.npts - 1).astype(np.int64)
        np.testing.assert_array_equal(last, got.end)
        assert np.isnat(got.times([-1], [0])).all()
        for k, samples in enumerate(want.data):
            np.testing.assert_array_equal(got.samples(k), samples)


class TestResponse:
    def test_it_waits(self):
        """The responses are found at the call, where the warnings are."""
        spool = seis.Spool(seis.Patch.from_obspy(trace) for trace in obspy.read())
        with pytest.warns(sw.ResponseWarning):
            out = spool.remove_response(obspy.read_inventory(), end_stage=1)
        assert all(waits(patch) for patch in out)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            held = out.demean().load()
        assert [p.data.dtype for p in held] == [np.float64] * 3

    def test_the_sensitivity_waits(self):
        """In the type that the call states: float32 stays, whole numbers
        become float64."""
        st, inventory = obspy.read(), obspy.read_inventory()
        for dtype, made in (("f4", np.float32), ("i4", np.float64)):
            patch = seis.Patch.from_obspy(st)
            patch = patch.update(data=(patch.data * 100).astype(dtype))
            out = seis.Spool([patch]).remove_sensitivity(inventory)
            assert waits(out[0]) and out[0].dtype == made
            now = patch.remove_sensitivity(inventory)
            np.testing.assert_array_equal(out[0].data, now.data)
            assert out[0].attrs["data_units"] == now.attrs["data_units"] == "m/s"

    def test_the_inventory_is_that_of_the_call(self):
        """Whatever becomes of it before the samples are used."""
        trace = obspy.read()[0]
        spool = seis.Spool([seis.Patch.from_obspy(trace)])
        for polynomial in (False, True):
            inventory = obspy.read_inventory().select(station=trace.stats.station)
            (channel, *_) = inventory.select(channel="EHZ", time=trace.stats.starttime)[
                0
            ][0]
            response = channel.response
            if polynomial:
                like = dict(
                    stage_sequence_number=1,
                    stage_gain=1.0,
                    stage_gain_frequency=1.0,
                    input_units="M/S",
                    output_units="COUNTS",
                    frequency_lower_bound=0.0,
                    frequency_upper_bound=50.0,
                    approximation_lower_bound=0.0,
                    approximation_upper_bound=1.0,
                    maximum_error=0.0,
                    coefficients=[1.0, 2.0],
                )
                response.response_stages = [PolynomialResponseStage(**like)]
            out = spool.remove_response(inventory)
            before = out[0].data
            if polynomial:
                response.response_stages[0].coefficients[0] = 9.0
            else:
                response.response_stages[0].stage_gain *= 2
                response.response_stages[0].poles.clear()
            np.testing.assert_array_equal(out[0].data, before)
            changed = spool.remove_response(inventory)[0].data
            assert not np.array_equal(changed, before)

    def test_its_error_names_the_patch(self, monkeypatch):
        spool = seis.Spool([seis.Patch.from_obspy(obspy.read())])
        out = spool.remove_response(obspy.read_inventory()).demean()

        def fails(*args, **kwargs):
            raise MemoryError("no room")

        monkeypatch.setattr(_response.np, "stack", fails)
        with pytest.raises(
            MemoryError, match=r"no room \(patch BW\.RJOB\.\.EHZ and 2 more "
        ) as e:
            out[0].data  # noqa: B018
        assert str(e.value).startswith("remove_response: no room")
        with pytest.raises(MemoryError, match=r"^patch 0: .*no room$"):
            out.load()
        now = spool.set_backend("numpy")
        with pytest.raises(MemoryError, match=r"^no room$"):
            now.remove_response(obspy.read_inventory())

    def test_an_error_that_takes_no_text_is_kept(self, monkeypatch):
        """That of numpy's `MemoryError` is made of a shape and a dtype."""
        spool = seis.Spool([seis.Patch.from_obspy(obspy.read())])
        monkeypatch.setattr(_response, "_divided", lambda *_: np.empty((10**9, 10**7)))
        out = spool.remove_sensitivity(obspy.read_inventory())
        for use, named in (
            (lambda: out[0].data, r"\(patch BW\.RJOB\.\.EHZ and 2 more "),
            (out.load, "^patch 0: "),
        ):
            with pytest.raises(MemoryError, match=r"^Unable to allocate") as e:
                use()
            assert any(n.startswith("remove_sensitivity: ") for n in e.value.__notes__)
            assert any(re.search(named, n) for n in e.value.__notes__)

    def test_many_at_once(self):
        """Long enough for the threads, of the spool and of the channels."""
        like = seis.Patch.from_obspy(obspy.read())
        rng = np.random.default_rng(0)
        n = 60_000
        time = seis.get_coord(start=START, step=0.01, shape=n)
        coords = whole(like) | {"time": time}
        patches = [
            seis.Patch(rng.normal(size=(3, n)), coords, like.dims) for _ in range(40)
        ]
        inventory = obspy.read_inventory()
        held = seis.Spool(patches).remove_response(inventory).load()
        for a, b in zip(held, patches, strict=True):
            alone = b.remove_response(inventory)
            assert a.data.tobytes() == alone.data.tobytes()

    @pytest.mark.skipif(sys.platform != "linux", reason="forks beside threads")
    def test_a_fork_while_a_thread_computes(self):
        """The child has the locks that the thread holds, but not the thread."""
        run = [sys.executable, "-W", "ignore", "-c", FORKS]
        done = subprocess.run(run, capture_output=True, text=True, timeout=300)
        assert done.stdout.split() == ["0"] * 5, done.stderr[-2000:]
