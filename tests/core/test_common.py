"""Tests of the shared Rust bindings and the zero-copy contract (numpy and Arrow)."""

import ctypes
import functools
import gc
import importlib
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from seis._seis import common
from seis._seis.common import _testing as testing

from seis.test import assert_runs_on_seis_pool, assert_strings_moved, thread_census


def test_inputs_are_not_copied():
    for a in (np.arange(5.0), np.arange(5), np.ones((2, 3), dtype=bool)):
        assert common._data_address(a) == a.ctypes.data
    with pytest.raises(ValueError, match="float64, int64 or bool"):
        common._data_address(np.zeros(2, dtype=np.float32))


def test_unaligned_and_strided_views():
    rec = np.zeros(3, dtype=[("a", "i1"), ("b", "f8")])
    with pytest.raises(ValueError, match="unaligned or its strides"):
        common._data_address(rec["b"])
    strided = np.arange(10.0)[::2]
    assert common._data_address(strided) == strided.ctypes.data


def test_helpers_selftest():
    for shape in ((3,), (2, 3), (2, 2, 2), (1, 1, 1, 2)):
        a = np.zeros(shape)
        out = testing._helpers_selftest(a)
        assert out["address"][0] == a.ctypes.data
    assert out["matrix"].tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert out["text"].to_pylist() == ["A", "BC"] and len(out["empty"]) == 0
    assert out["text"].type == pa.large_string()
    assert out["_input_addresses"] == {}
    for arr in (out["values"], out["matrix"]):
        assert arr.flags.owndata is False and arr.base is not None
    with pytest.raises(ValueError, match="numpy array"):
        testing._helpers_selftest([1.0])
    with pytest.raises(ValueError, match="dtype float64"):
        testing._helpers_selftest(np.zeros(2, dtype=np.int64))


def test_auxiliary_plane():
    s, d, r = common.auxiliary_plane(
        np.array([30.0]), np.array([60.0]), np.array([90.0])
    )
    for arr in (s, d, r):  # (moved, not copied)
        assert arr.flags.owndata is False and arr.base is not None
    np.testing.assert_allclose([s[0], d[0], r[0]], [210.0, 30.0, 90.0], atol=1e-9)
    # A vertical plane with rake -90: the auxiliary plane is horizontal with
    # a downward normal, the same double couple as (210, 0, -90).
    s, d, r = common.auxiliary_plane(
        np.array([30.0, 0.0]), np.array([90.0, 90.0]), np.array([-90.0, -90.0])
    )
    np.testing.assert_allclose(
        np.c_[s, d, r], [[210.0, 0.0, -90.0], [180.0, 0.0, -90.0]], atol=1e-9
    )


def test_double_couples():
    strike, dip, rake, m0 = np.array([[0.0, 0], [90, 45], [0, 90], [2, 3]])
    got = common.double_couples(strike, dip, rake, m0)
    assert got.flags.owndata is False and got.base is not None
    want = [[0, 0, 0, 0, 0, -2], [3, 0, -3, 0, 0, 0]]
    np.testing.assert_allclose(got, want, atol=1e-15)


def test_length_mismatch():
    with pytest.raises(ValueError, match="dip has 3 elements but strike has 2"):
        common.auxiliary_plane(np.zeros(2), np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError, match="m0 has 1 elements but strike has 2"):
        common.double_couples(np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(1))


def test_wrong_dtype():
    with pytest.raises(TypeError):
        common.auxiliary_plane(np.zeros(2, dtype=np.int64), np.zeros(2), np.zeros(2))


@given(arrays(np.float64, st.integers(0, 50)))
def test_fuzz_never_crashes(x):
    s, d, r = common.auxiliary_plane(x, x, x)
    assert len(s) == len(d) == len(r) == len(x)


POOL_PROBE = """
import os, sys
headroom, one_cpu = int(sys.argv[1]), sys.argv[2] == "1"
if one_cpu:
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import numpy as np
from seis._seis import common
from seis._seis.common import _testing
if headroom:  # the limit is what the process holds now plus the headroom
    import resource
    status = open("/proc/self/status").read()
    size = int(status.split("VmSize:")[1].split()[0]) * 1024
    resource.setrlimit(resource.RLIMIT_AS, (size + headroom, size + headroom))
if one_cpu:  # (the halving alone, without the address-space cap)
    n = _testing._build_pool(int(os.environ["RAYON_NUM_THREADS"]))
    from seis.test import thread_census
    print(n, thread_census()["seis"])
    sys.exit()
n = _testing._pool_threads()
z = np.zeros(1000)
strike, *_ = common.auxiliary_plane(z, np.full(1000, 45.0), z)
print(n, strike.shape[0])
"""


def _pool_probe(threads, headroom, one_cpu=False, **extra):
    env = {
        **os.environ,
        "RUST_MIN_STACK": str(2**21),  # rayon's stacks follow it
        "RAYON_NUM_THREADS": str(threads),
        "MALLOC_ARENA_MAX": "2",
        "OPENBLAS_NUM_THREADS": "1",
        # numexpr (imported by pandas when installed) starts its own pool,
        # whose stacks would not fit in the capped address space
        "NUMEXPR_MAX_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        **extra,
    }
    proc = subprocess.run(
        [sys.executable, "-c", POOL_PROBE, str(headroom), "1" if one_cpu else "0"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return [int(x) for x in proc.stdout.split()]


class TestPool:
    """Parallel work runs on seis's own pool, which never panics."""

    def test_requested_threads(self):
        assert _pool_probe(3, 0) == [3, 1000]

    def test_rayon_thread_settings(self):
        """The pool reads the same settings as rayon's own."""
        assert _pool_probe("", 0, RAYON_RS_NUM_CPUS="2") == [2, 1000]
        cpus = os.cpu_count()
        assert _pool_probe(0, 0, RAYON_RS_NUM_CPUS="2") == [cpus, 1000]

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
    def test_after_fork(self):
        """A forked child builds its own pool instead of hanging on the parent's."""
        code = (
            "import os, numpy as np\n"
            "from seis._seis import common\n"
            "z = np.zeros(1000)\n"
            "common.auxiliary_plane(z, z + 45.0, z)\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    common.auxiliary_plane(z, z + 45.0, z)\n"
            "    os._exit(0)\n"
            "_, status = os.waitpid(pid, 0)\n"
            "print(os.waitstatus_to_exitcode(status))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "RAYON_NUM_THREADS": "2"},
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        assert proc.stdout.split() == ["0"]

    @pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS is Linux-specific")
    def test_shrinks_when_threads_cannot_start(self):
        """
        512 threads need more address space than 768 MiB above the
        process's size allows (rayon reserves a 2 MiB stack per thread), so
        the pool halves until it fits. The limit is set from the measured
        size after imports, so it does not depend on which numpy or BLAS the
        environment loads.

        On one CPU (as on a loaded machine) a worker starts only after the
        spawns that follow it, so its first allocations met an address
        space the later stacks had used up (Rust aborts), and the stopped
        workers of a failed attempt still held their stacks when the next
        attempt started. The pool waits for each worker to start, and joins
        a failed attempt's workers first: 256 fit, every time, and the
        process holds the pool's threads only. (256 stacks of 2 MiB fit in
        the headroom and 512 do not; leftover stacks made it shrink to 128
        or less.)
        """
        for _ in range(3):
            threads, named = _pool_probe(512, 768 * 2**20, one_cpu=True)
            assert threads == named == 256
        # seis's own pool stays within the limit to begin with (see
        # TestAddressSpaceLimit): it does not reach the halving.
        threads, rows = _pool_probe(512, 768 * 2**20)
        assert 1 <= threads < 256 and rows == 1000


RLIMIT_CALL = """
import resource, sys
import numpy as np
import pandas  # (Arrow's threads too, as in real use)
def size():
    status = open("/proc/self/status").read()
    return int(status.split("VmSize:")[1].split()[0]) * 1024
n = int(sys.argv[2])
lat = np.linspace(-80.0, 80.0, n)
lon, far = np.zeros(n), lat[::-1].copy()
args = (lon,) * 4 if sys.argv[3] == "zeros" else (lat, lon, far, lon + 1.0)
from seis._seis import common
from seis._seis.common import _testing
limit = size() + int(sys.argv[1]) * 2**20
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
try:
    out = common.wgs84_inverse(*args)
    print("ok", _testing._pool_threads(), len(out[0]))
except RuntimeError as e:
    print("RuntimeError", e)
"""


def _rlimit_call(
    headroom_mib: int, n: int = 2**20, min_stack: int | None = None, args="spread"
) -> list[str]:
    # All CPUs and glibc's own arenas: none of the settings that hide it.
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("RAYON_NUM_THREADS", "RAYON_RS_NUM_CPUS", "MALLOC_ARENA_MAX")
        and "NUM_THREADS" not in k
        and k != "RUST_MIN_STACK"
    }
    if min_stack is not None:
        env["RUST_MIN_STACK"] = str(min_stack)
    proc = subprocess.run(
        [sys.executable, "-c", RLIMIT_CALL, str(headroom_mib), str(n), args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout.split()


@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS is Linux-specific")
class TestAddressSpaceLimit:
    """
    Under a finite RLIMIT_AS, seis's pool takes at most half the address
    space left, at 66 MiB a worker (its stack and its glibc malloc arena),
    so the work keeps the other half. Without the cap, every CPU's worker
    reserved an arena and the work's own allocations then failed, which
    aborts the process (on 16 CPUs, 400 MiB above the process's size).
    """

    def test_parallel_work_fits(self):
        word, threads, rows = _rlimit_call(400)
        assert word == "ok" and int(rows) == 2**20
        assert 1 <= int(threads) <= min(os.cpu_count(), 3)

    def test_too_small_a_limit_is_an_error(self):
        word, *message = _rlimit_call(40)
        assert word == "RuntimeError"
        assert "less than twice the 66 MiB one worker thread needs" in " ".join(message)

    def test_no_worker_beyond_half_the_space_left(self):
        # A 256 MiB stack makes a worker 320 MiB: one would fit in 400 MiB
        # but leave 80 MiB, too little for this work, and abort the process
        # (forcing one worker did).
        word, *message = _rlimit_call(400, 2**21, 256 * 2**20, "zeros")
        assert word == "RuntimeError"
        assert "less than twice the 320 MiB one worker thread needs" in " ".join(
            message
        )

    def test_limit_set_before_import(self):
        # Under a limit from the start (a batch job), the allocator's arenas
        # are reserved 64 MiB at a time rather than 1 GiB, so the pool still
        # gets workers within 1100 MiB above the interpreter's size.
        code = """
import resource, sys
import numpy as np
def size():
    status = open("/proc/self/status").read()
    return int(status.split("VmSize:")[1].split()[0]) * 1024
before = size()
resource.setrlimit(resource.RLIMIT_AS, (before + 1100 * 2**20,) * 2)
from seis._seis import common
from seis._seis.common import _testing
z = np.zeros(1000)
strike, *_ = common.auxiliary_plane(z, np.full(1000, 45.0), z)
print(_testing._pool_threads(), strike.shape[0], (size() - before) >> 20)
"""
        env = {k: v for k, v in os.environ.items() if "NUM_THREADS" not in k}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        threads, rows, grown = map(int, proc.stdout.split())
        assert threads >= 1 and rows == 1000
        assert grown < 1024, grown

    def test_reading_the_limit(self):
        status = "Name:\tpython\nVmSize:\t  1048576 kB\nVmRSS:\t 10 kB\n"
        limits = (
            "Limit                     Soft Limit   Hard Limit   Units\n"
            "Max address space         {} {} bytes\n"
        )
        read = testing._address_space
        assert read(limits.format(2**31, 2**31), status, 4)[0] == 2**30
        assert read(limits.format(2**29, 2**31), status, 4)[0] == 0
        assert read(limits.format("unlimited", "unlimited"), status, 4)[0] is None
        assert read("", status, 4)[0] is None
        assert read(limits.format(2**31, 2**31), "", 4)[0] is None
        # This process has no limit: the threads asked for.
        assert read("", "", 7)[1] == 7


ALLOCATORS = """
import sys
import numpy as np
first = sys.argv[1]
if first == "pyarrow":
    import pyarrow as pa
from seis._seis import common
import pyarrow as pa
from concurrent.futures import ThreadPoolExecutor
def work(k):
    z = np.zeros(10_000)
    for _ in range(20):
        strike, *_ = common.auxiliary_plane(z, z + k, z)
        text = pa.array([str(i % 300) for i in range(1000)])
        uniques = common._testing._factorize_strings(text)["uniques"]
        table = pa.table({"x": np.arange(300.0) + k, "s": uniques})
    return float(strike.sum()) + table.num_rows
with ThreadPoolExecutor(4) as pool:
    print(len(list(pool.map(work, range(8)))))
"""


@pytest.mark.parametrize("first", ["pyarrow", "seis"])
def test_allocators_coexist(first):
    """
    seis's allocator (mimalloc, except on macOS) and pyarrow's (its own
    mimalloc or jemalloc) share a process in either import order: arrays
    and Arrow strings made and freed from several threads, then a clean
    interpreter exit.
    """
    proc = subprocess.run(
        [sys.executable, "-c", ALLOCATORS, first],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.split() == ["8"]


VENDOR = Path(__file__).parents[2] / "vendor"
NLL_DATA = Path(__file__).parents[1] / "nonlinloc" / "data"
REAL_PHASE_SEL = (
    "    1   2016 10 14 00:00:09.048        9.048  0.2871 42.8176  13.2261"
    "   8.00  0.899 0.288  34  32  66  22  29.67\n"
    "   IV    T1202     P      11.6100    2.5620 2.00e-01  0.0539  20.7071"
    "   0.4674\n"
)
STATIONXML = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b'<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">'
    b"<Source>test</Source><Created>2020-01-01T00:00:00</Created>"
    b'<Network code="XX" startDate="2000-01-01T00:00:00">'
    b'<Station code="STA" startDate="2000-01-01T00:00:00">'
    b"<Latitude>1</Latitude><Longitude>2</Longitude><Elevation>3</Elevation>"
    b"<Site><Name>site</Name></Site>"
    b'<Channel code="HHZ" locationCode="00" startDate="2010-01-01T00:00:00">'
    b"<Latitude>1</Latitude><Longitude>2</Longitude><Elevation>3</Elevation>"
    b"<Depth>0</Depth><Azimuth>0</Azimuth><Dip>-90</Dip></Channel>"
    b"</Station></Network></FDSNStationXML>"
)


def _module(name):
    return importlib.import_module(f"seis._seis.{name}")


def _reader(module, function, path):
    return lambda: getattr(_module(module), function)((VENDOR / path).read_text())


def _nll(function, name):
    return _reader("nonlinloc", function, NLL_DATA / name)


@functools.cache
def _document():
    return _module("stationxml").parse(STATIONXML)


@functools.cache
def _model():
    return _module("taup").Model.builtin("iasp91")


def _travel_times():
    return _model().travel_times(np.zeros(2), np.ones(2), np.zeros(2), ["P", "S"])


#: Calls with text columns, and the releases of the GIL each makes.
RELEASES = {
    "put_str": (lambda: testing._text_column(["a"], how="put_str"), 1),
    "factorize": (lambda: testing._factorize_strings(["a", "b"]), 1),
    "selftest": (lambda: testing._helpers_selftest(np.zeros(2)), 1),
    "hash-fpfit": (_reader("hash", "parse_fpfit_phase", "hash/north1.phase"), 1),
    "hash-scedc": (_reader("hash", "parse_scedc_phase", "hash/north2.phase"), 1),
    "hash-stations": (_reader("hash", "parse_stations", "hash/scsn.stations"), 1),
    "hypoinverse-archive": (
        _reader("hypoinverse", "read_archive", "hypoinverse/testone/testone.arc"),
        1,
    ),
    "nonlinloc-obs": (_nll("parse_obs", "picks.obs"), 1),
    "nonlinloc-hyp": (_nll("parse_hyp", "event.hyp"), 1),
    "real": (lambda: _module("real").parse_phase_sel(REAL_PHASE_SEL), 1),
    "growclust": (lambda: _module("growclust").parse_station_list("A 1 2\n", 1), 1),
    "taup": (_travel_times, 1),
    "stationxml": (lambda: _module("stationxml").parse(STATIONXML), 1),
    # the document's text columns were built as it was read
    "stationxml-columns": (lambda: _document().columns(), 0),
}


class TestArrowStrings:
    def test_outputs_are_moved(self):
        out = assert_strings_moved(
            testing._factorize_strings, pd.Series(["a", "b\x00", "a"], dtype="str")
        )
        assert out["uniques"].to_pylist() == ["a", "b\x00"]  # trailing NUL kept
        wrapped = pd.array(out["uniques"], dtype="str")
        assert str(wrapped.dtype) == "str"

    #: The ways `_text_column` builds a column without the GIL: the
    #: builders of ``common::Unlocked``, in a serial release (``text``,
    #: ``fields``, ``take``) and on seis's pool (``pool``), and ``put_str``.
    RELEASED = ("text", "fields", "take", "pool", "put_str")

    @pytest.mark.parametrize("how", [*RELEASED, "held"])
    def test_moved_as_put(self, how):
        out = assert_strings_moved(testing._text_column, ["a", "", "b\x00"], how=how)
        assert out["text"].to_pylist() == ["a", "", "b\x00"]

    @pytest.mark.parametrize("how", RELEASED)
    def test_built_without_the_gil(self, monkeypatch, how):
        # pyarrow's import of a column releases the GIL too: a stub takes
        # the capsules instead, so building the column is the only release.
        imports = []

        class Array:
            @staticmethod
            def _import_from_c_capsule(schema, array):
                imports.append(1)

        monkeypatch.setattr(pa, "Array", Array)
        values = [f"station-{i:07d}" for i in range(1_000_000)]
        ticks, stop = [0], threading.Event()

        def spin():
            while not stop.is_set():
                ticks[0] += 1
                time.sleep(1e-5)

        def turns(how):
            before = ticks[0]
            testing._text_column(values, how=how)
            return ticks[0] - before

        # The spinning thread hands the GIL back at every sleep, and the
        # switch interval, set before it starts (a wait already under way
        # keeps the interval it began with), is too long for it to take the
        # GIL by force: it runs only while this thread releases the GIL.
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1000.0)
        thread = threading.Thread(target=spin)
        attempts = []
        try:
            thread.start()
            while ticks[0] == 0:
                time.sleep(1e-3)
            for _ in range(10):  # (a few tries for a busy machine)
                # The control: the same call, the column built with the GIL
                # held (tens of ms, as long as the build it controls).
                attempts.append((turns("held"), turns(how)))
                if attempts[-1][1]:
                    break
        finally:
            sys.setswitchinterval(interval)
            stop.set()
            thread.join()
        assert len(imports) == 2 * len(attempts)
        assert all(held == 0 for held, _ in attempts), attempts
        assert attempts[-1][1] > 0, "the text column was built with the GIL held"

    def test_text_column_refuses_an_unknown_way(self):
        with pytest.raises(ValueError, match="unknown how"):
            testing._text_column(["a"], how="nowhere")

    @pytest.mark.parametrize(
        ("call", "releases"), list(RELEASES.values()), ids=list(RELEASES)
    )
    def test_one_release_per_call(self, call, releases):
        # Only the helpers counted here lend the token that builds text, so
        # a call building its text columns in releases of their own (each
        # a wait to take the GIL back) has more than its one.
        call()  # (lazy set-up: the pool, a built-in model, the document)
        before = testing._releases()
        call()
        assert testing._releases() - before == releases

    def test_move_check_detects_copies(self):
        def copied():
            return {"text": pa.array(["a"] * 1000, type=pa.large_string())}

        with pytest.raises(AssertionError, match="copied"):
            assert_strings_moved(copied)
        with pytest.raises(AssertionError, match="no text column"):
            assert_strings_moved(lambda: {"count": 3})
        # a numeric column is checked too, also when empty
        with pytest.raises(AssertionError, match=r"^x$"):
            assert_strings_moved(lambda: {"x": np.zeros(0)})

    @pytest.mark.parametrize("kind", [pa.string(), pa.large_string(), pa.string_view()])
    def test_types_zero_copy(self, kind):
        a = pa.array(
            ["station-long-name-" + "x" * k for k in (1, 2, 1)] + [None], type=kind
        )
        out = testing._factorize_strings(a, _debug_input_addresses=True)
        assert out["codes"].tolist() == [0, 1, 0, -1]
        assert out["uniques"].to_pylist() == [a[0].as_py(), a[1].as_py()]
        assert out["null_count"] == 1 and out["n_chunks"] == 1
        seen = set(out["_input_addresses"].values())
        buffers = {b.address for b in a.buffers()[1:] if b is not None}
        assert seen == buffers

    def test_pandas_str_series(self):
        s = pd.Series(["AA", "BB", None, "AA"])
        assert str(s.dtype) == "str"
        out = testing._factorize_strings(s, _debug_input_addresses=True)
        assert out["codes"].tolist() == [0, 1, -1, 0]
        chunk = s.array._pa_array.chunk(0)
        assert (
            out["_input_addresses"]["values[0].offsets"] == chunk.buffers()[1].address
        )
        assert out["_input_addresses"]["values[0].data"] == chunk.buffers()[2].address

    def test_python_backed_strings(self):
        s = pd.Series(["a", None, "b"], dtype=pd.StringDtype("python"))
        assert testing._factorize_strings(s)["codes"].tolist() == [0, -1, 1]

    def test_chunks_are_iterated(self):
        ca = pa.chunked_array([["a", "b"], ["b", "c"]])
        out = testing._factorize_strings(ca, _debug_input_addresses=True)
        assert out["codes"].tolist() == [0, 1, 1, 2] and out["n_chunks"] == 2
        assert "values[1].data" in out["_input_addresses"]

    @pytest.mark.parametrize(
        "values",
        [
            pa.array(["a", "b", "a"], type=pa.large_string()),
            pa.array(["a", "b", "a"], type=pa.string()),
            ["a", "b", "a"],
            ("a", "b", "a"),
            np.array(["a", "b", "a"]),
            pd.Series(["a", "b", "a"], dtype="str"),
            pd.Series(["a", "b", "a"], dtype=object),
        ],
        ids=["large_string", "string", "list", "tuple", "numpy", "str", "object"],
    )
    def test_every_text_form(self, values):
        # Binding text is large_string, and bindings take it (and the other
        # usual forms) back.
        for valid in (False, True):
            out = testing._factorize_strings(values, valid=valid)
            assert out["codes"].tolist() == [0, 1, 0]
            assert out["uniques"].type == pa.large_string()
        back = testing._factorize_strings(out["uniques"])  # round trip
        assert back["uniques"].to_pylist() == ["a", "b"]

    @pytest.mark.parametrize(
        "values",
        [
            pa.array(["a", None], type=pa.large_string()),
            pa.array(["a", None], type=pa.string()),
            ["a", None],
            pd.Series(["a", None], dtype="str"),
        ],
    )
    def test_nulls_kept_or_refused(self, values):
        out = testing._factorize_strings(values)
        assert out["codes"].tolist() == [0, -1] and out["null_count"] == 1
        with pytest.raises(ValueError, match="values: must not hold missing values"):
            testing._factorize_strings(values, valid=True)

    def test_copied_sequences_record_no_addresses(self):
        out = testing._factorize_strings(["a"], _debug_input_addresses=True)
        assert out["_input_addresses"] == {} and out["n_chunks"] == 0

    def test_rejected(self):
        for bad in ("abc", 5, [1, 2], np.array([1.0])):
            with pytest.raises(ValueError, match="or a sequence of str"):
                testing._factorize_strings(bad)
        with pytest.raises(ValueError, match="not a string type"):
            testing._factorize_strings(pa.array([1, 2]))
        with pytest.raises(ValueError, match=r"Arrow type Dictionary.*not supported"):
            testing._factorize_strings(pa.array(["a", "a"]).dictionary_encode())

    def test_bad_capsule(self):
        class Fake:
            def __arrow_c_array__(self, requested_schema=None):
                raise RuntimeError("boom")

        with pytest.raises(ValueError, match="not a readable Arrow array"):
            testing._factorize_strings(Fake())

    @pytest.mark.parametrize("stream", [False, True])
    def test_invalid_utf8(self, stream):
        # Arrow trusts its producer; the import checks the bytes.
        bad = pa.array([b"ok", b"\xff\xfe"], pa.binary()).cast(pa.string(), safe=False)
        if stream:
            bad = pa.chunked_array([pa.array(["fine"]), bad])
        with pytest.raises(
            ValueError, match=r"not a readable Arrow array.*(?i:utf-?8)"
        ):
            testing._factorize_strings(bad)

    @settings(max_examples=50)
    @given(st.lists(st.one_of(st.none(), st.text(max_size=20)), max_size=40))
    def test_fuzz_factorize(self, values):
        codes, uniques = pd.factorize(
            pd.Series(values, dtype=object), use_na_sentinel=True
        )
        out = testing._factorize_strings(pa.array(values, type=pa.string()))
        assert out["codes"].tolist() == codes.tolist()
        assert out["uniques"].to_pylist() == list(uniques)


# The C data interface structs (Arrow specification), to build providers
# that count releases or break one rule of the interface.
_RELEASE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class _ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.c_void_p),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


_capsule_new = ctypes.pythonapi.PyCapsule_New
_capsule_new.restype = ctypes.py_object
_capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_ARRAY_NAME = b"arrow_array"


class CountingProvider:
    """
    An ``__arrow_c_array__`` provider of a pyarrow array whose release
    callback is counted (and chained to pyarrow's), so a test sees whether
    the consumer released what it imported. ``break_struct`` edits the
    exported struct before it is handed over (and the edit is undone before
    pyarrow's release runs).
    """

    def __init__(self, array, break_struct=None):
        self.array = array
        self.break_struct = break_struct
        self.released = 0
        self._keep = []

    def __arrow_c_array__(self, requested_schema=None):
        struct = _ArrowArray()
        schema = self.array.type.__arrow_c_schema__()
        self.array._export_to_c(ctypes.addressof(struct))
        original = dict((k, getattr(struct, k)) for k, _ in _ArrowArray._fields_)
        chained = ctypes.cast(original["release"], _RELEASE)

        def release(ptr):
            s = _ArrowArray.from_address(ptr)
            for k, v in original.items():
                setattr(s, k, v)
            chained(ptr)
            s.release = None
            self.released += 1

        callback = _RELEASE(release)
        self._keep += [struct, callback]
        struct.release = ctypes.cast(callback, ctypes.c_void_p).value
        if self.break_struct is not None:
            self.break_struct(struct, self._keep)
        return schema, _capsule_new(ctypes.addressof(struct), _ARRAY_NAME, None)


class _Cached:
    """A provider that hands out the same capsules every time."""

    def __init__(self, obj, stream=False):
        self.stream = stream
        self.capsules = obj.__arrow_c_stream__() if stream else obj.__arrow_c_array__()

    def __getattr__(self, name):
        if name == ("__arrow_c_stream__" if self.stream else "__arrow_c_array__"):
            return lambda requested_schema=None: self.capsules
        raise AttributeError(name)


class _Pair:
    """A provider of a given schema capsule and array capsule."""

    def __init__(self, schema, array):
        self.pair = (schema, array)

    def __arrow_c_array__(self, requested_schema=None):
        return self.pair


def _null_buffer(index):
    def edit(struct, keep):
        buffers = (ctypes.c_void_p * struct.n_buffers).from_address(struct.buffers)
        mine = (ctypes.c_void_p * struct.n_buffers)(*buffers)
        mine[index] = None
        keep.append(mine)
        struct.buffers = ctypes.addressof(mine)

    return edit


def _set(**fields):
    def edit(struct, keep):
        for k, v in fields.items():
            setattr(struct, k, v)

    return edit


class TestArrowMalformed:
    """A malformed or reused provider raises ValueError, never a panic."""

    @pytest.mark.parametrize("stream", [False, True])
    def test_reused_capsule(self, stream):
        text = pa.chunked_array([["a", "b"]]) if stream else pa.array(["a", "b"])
        cached = _Cached(text, stream)
        assert testing._factorize_strings(cached)["codes"].tolist() == [0, 1]
        with pytest.raises(ValueError, match="already released"):
            testing._factorize_strings(cached)

    def test_released_schema(self):
        schema = pa.string().__arrow_c_schema__()
        pa.DataType._import_from_c_capsule(schema)  # moves (releases) it
        _, array = pa.array(["a"]).__arrow_c_array__()
        with pytest.raises(ValueError, match="schema was already released"):
            testing._factorize_strings(_Pair(schema, array))

    @pytest.mark.parametrize(
        "schema_of, array, match",
        [
            (pa.array(["a"]), pa.array([1]), "2 buffers, but type Utf8 has 3"),
            (pa.array([1]), pa.array(["a"]), "3 buffers, but type Int64 has 2"),
            (pa.array(["a"]), pa.array([1.0]), "2 buffers, but type Utf8 has 3"),
            (
                pa.array(["a"], pa.string_view()),
                pa.array([True]),
                "2 buffers, but type Utf8View has at least 3",
            ),
        ],
    )
    def test_schema_disagrees_with_array(self, schema_of, array, match):
        schema, _ = schema_of.__arrow_c_array__()
        _, data = array.__arrow_c_array__()
        with pytest.raises(ValueError, match=match):
            testing._factorize_strings(_Pair(schema, data))

    @pytest.mark.parametrize(
        "edit, match",
        [
            (_set(n_buffers=1), "1 buffers, but type Utf8 has 3"),
            (_set(n_buffers=0, buffers=None), "0 buffers"),
            (_set(buffers=None), "buffer list is null"),
            (_null_buffer(1), "buffer 1 is null"),
            (_set(length=-1), "negative length"),
            (_set(offset=2**62), "too large"),
            (_set(n_children=1), "children or a dictionary"),
        ],
    )
    def test_broken_struct_is_refused_and_released(self, edit, match):
        provider = CountingProvider(pa.array(["a", "b", "c"]), edit)
        with pytest.raises(ValueError, match=match):
            testing._factorize_strings(provider)
        gc.collect()
        assert provider.released == 1

    def test_null_count_comes_from_the_bitmap(self):
        # A producer's wrong null count does not turn a null into a value.
        provider = CountingProvider(pa.array(["a", None, "b"]), _set(null_count=0))
        got = testing._factorize_strings(provider)
        assert got["codes"].tolist() == [0, -1, 1] and got["null_count"] == 1
        assert provider.released == 1

    def test_broken_string_struct(self):
        provider = CountingProvider(pa.array(["a", None]), _null_buffer(2))
        with pytest.raises(ValueError, match="buffer 2 is null"):
            testing._factorize_strings(provider)
        assert provider.released == 1
        # Even an empty string array has an offsets buffer (arrow-rs's own
        # check, an error too).
        empty = CountingProvider(pa.array([], pa.string()), _null_buffer(1))
        with pytest.raises(ValueError, match="position 1 is null"):
            testing._factorize_strings(empty)
        views = pa.array(["a" * 20, "b"], pa.string_view())
        assert len(views.buffers()) == 3  # validity, views, one data buffer
        provider = CountingProvider(views, _null_buffer(1))
        with pytest.raises(ValueError, match="buffer 1 is null"):
            testing._factorize_strings(provider)


class TestArrowRelease:
    """Every imported struct is released once the import is dropped."""

    def test_release_callback_runs(self):
        numbers = CountingProvider(pa.array([1.0, 2.0, 3.0]))
        text = CountingProvider(pa.array(["a", None, "b"]))
        for k in range(1, 6):
            testing._factorize_strings(text)
            # An error after the import releases too.
            with pytest.raises(ValueError, match="not a string type"):
                testing._factorize_strings(numbers)
            assert numbers.released == text.released == k

    def test_pool_returns_to_start(self):
        def round_trip():
            s = pa.array([f"s{k}" for k in range(10_000)])
            testing._factorize_strings(s)
            testing._factorize_strings(pa.chunked_array([s, s]))
            testing._factorize_strings(pd.Series(s.to_pylist(), dtype="str"))

        round_trip()
        gc.collect()
        start = pa.total_allocated_bytes()
        for _ in range(20):
            round_trip()
        gc.collect()
        assert pa.total_allocated_bytes() == start


class TestArrowSlices:
    """Arrays with a nonzero offset are read from that offset, in place."""

    @pytest.mark.parametrize("kind", [pa.string(), pa.large_string(), pa.string_view()])
    @pytest.mark.parametrize("stream", [False, True])
    def test_strings(self, kind, stream):
        values = [None if k % 4 == 0 else f"value-{k % 5}-{'x' * k}" for k in range(30)]
        a = pa.array(values, type=kind).slice(5, 19)
        source = pa.chunked_array([a]) if stream else a
        out = testing._factorize_strings(source, _debug_input_addresses=True)
        codes, uniques = pd.factorize(pd.Series(values[5:24], dtype=object))
        assert out["codes"].tolist() == codes.tolist()
        assert out["uniques"].to_pylist() == list(uniques)
        addresses = out["_input_addresses"]
        item = {pa.string(): 4, pa.large_string(): 8, pa.string_view(): 16}[kind]
        first = "values[0].views" if kind == pa.string_view() else "values[0].offsets"
        assert addresses[first] == a.buffers()[1].address + item * a.offset
        assert addresses[
            "values[0].data" + ("0" if kind == pa.string_view() else "")
        ] == (a.buffers()[2].address)

    def test_pandas_slice(self):
        s = pd.Series(["a", "b", None, "c", "b"], dtype="str").iloc[2:]
        out = testing._factorize_strings(s)
        assert out["codes"].tolist() == [-1, 0, 1]
        assert out["uniques"].to_pylist() == ["c", "b"]


class TestRowsChecked:
    """The row limit applies only when no input holds its rows in memory."""

    def test_broadcast_inputs_are_limited(self):
        big = np.broadcast_to(np.float64(1.0), (10,))
        assert big.strides == (0,)
        with pytest.raises(
            ValueError, match="rows of broadcast inputs: must be at most 9, got 10"
        ):
            testing._rows_checked([big, big], 9)
        assert testing._rows_checked([big, big], 10) == 10
        # One real input bounds the outputs: no limit.
        assert testing._rows_checked([big, np.zeros(10)], 0) == 10

    def test_zero_d_and_one_row(self):
        scalar = np.array(2.0)
        one = np.zeros(1)
        # 0-d: a scalar, outside the length check, and no memory per row.
        assert testing._rows_checked([scalar, np.zeros(5)], 0) == 5
        with pytest.raises(ValueError, match="at most 4,"):
            testing._rows_checked([scalar, np.broadcast_to(1.0, (5,))], 4)
        assert testing._rows_checked([scalar], 1) == 0  # (no input has rows)
        # One row (any stride) holds no rows: the limit applies.
        assert one.strides == (8,)
        with pytest.raises(ValueError, match="at most 0,"):
            testing._rows_checked([one, one], 0)
        assert testing._rows_checked([one, np.broadcast_to(1.0, (1,))], 1) == 1
        # One row is not broadcast to the others' length.
        with pytest.raises(ValueError, match="a1 has 3 elements but a0 has 1"):
            testing._rows_checked([one, np.zeros(3)], 10)

    def test_two_d_rows(self):
        rows = np.broadcast_to(np.arange(3.0), (6, 3))  # one real row, repeated
        assert testing._rows_checked([rows], 6) == 6
        with pytest.raises(ValueError, match="at most 5,"):
            testing._rows_checked([rows], 5)
        assert testing._rows_checked([np.zeros((6, 3))], 0) == 6


class TestWgs84:
    def test_outputs_moved_and_inputs_read_in_place(self):
        lat = np.array([40.0, 0.0])
        s, az, baz = common.wgs84_inverse(lat, lat, lat + 1.0, lat)
        for arr in (s, az, baz):
            assert arr.flags.owndata is False and arr.base is not None
        # Broadcast inputs take no memory: limited to MAX_ROWS rows.
        huge = np.broadcast_to(np.float64(0.0), (common.MAX_ROWS + 1,))
        with pytest.raises(ValueError, match="broadcast inputs"):
            common.wgs84_inverse(huge, huge, huge, huge)
        with pytest.raises(ValueError, match="lon2 has 1 elements"):
            common.wgs84_inverse(lat, lat, lat, lat[:1])


@pytest.mark.skipif(sys.platform != "linux", reason="/proc/self/task is Linux's")
class TestThreadCensus:
    def test_census(self):
        census = thread_census()
        assert set(census) == {"seis", "unnamed", "named"}
        testing._pool_threads()
        assert thread_census()["seis"] >= 1

    def test_seis_pool_passes(self):
        code = (
            "import numpy as np\n"
            "from seis._seis import common\n"
            "z = np.zeros(1000)\n"
            "common.auxiliary_plane(z, z + 45.0, z)\n"
        )
        assert assert_runs_on_seis_pool(code, threads=3)["seis"] == 3

    def test_global_pool_is_caught(self):
        code = (
            "from seis._seis.common import _testing\n"
            "assert _testing._sum_on_global_pool(10_000) == 49_995_000\n"
        )
        with pytest.raises(AssertionError, match="unnamed thread"):
            assert_runs_on_seis_pool(code, threads=3, settle=0.5)

    def test_late_worker_names_are_waited_for(self):
        """A pool worker that names itself only after the call returned (a
        thread started late on a loaded machine, as it made the HypoDD
        ``format_dt_ct`` pool check flaky) is not a global pool's thread."""
        code = (
            "import ctypes, threading, time\n"
            "def worker():\n"
            "    time.sleep(0.3)\n"
            "    ctypes.CDLL(None).prctl(15, b'seis-0', 0, 0, 0)\n"
            "    time.sleep(60)\n"
            "threading.Thread(target=worker, name='', daemon=True).start()\n"
        )
        assert assert_runs_on_seis_pool(code, threads=1)["seis"] == 1

    def test_no_parallel_work_is_caught(self):
        with pytest.raises(AssertionError, match="0 seis pool threads"):
            assert_runs_on_seis_pool("pass", threads=2, settle=0.5)
        with pytest.raises(AssertionError, match="ZeroDivisionError"):
            assert_runs_on_seis_pool("1 / 0")
