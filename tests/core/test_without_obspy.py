"""
seis without ObsPy: which modules may import it at their top, and an
interpreter where ObsPy cannot be imported that reads QuakeML and StationXML,
runs programs on the tables and writes QuakeML and StationXML.
"""

from __future__ import annotations

import ast
import io
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
import pytest
from _rich import rich_catalog, without_catalog_id

import seis
import seis.io as sio
from seis import core, examples
from seis.io import quakeml
from seis.test._selftest import CHECKS

#: The modules that import ObsPy at their top (AGENTS.md, "ObsPy at the
#: boundary"): ObsPy's event objects and formats.
BOUNDARY = {"seis.core._frozen", "seis.core._obspy"}
#: Tools that compare seis with the original programs, ObsPy among them.
COMPARISONS = ("seis.benchmark", "seis.test.reference")


def _imports(body) -> set[str]:
    """The packages the statements ``body`` import when they run (not those of
    functions, nor of ``if TYPE_CHECKING:``)."""
    found = set()
    for node in body:
        if isinstance(node, ast.Import):
            found |= {alias.name.partition(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            found.add((node.module or "").partition(".")[0])
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        elif isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            found |= _imports(node.orelse)
        else:
            for field in ("body", "orelse", "finalbody", "handlers"):
                found |= _imports(getattr(node, field, []))
    return found


def test_top_level_obspy_imports():
    root = Path(seis.__file__).parent
    found = set()
    for path in root.rglob("*.py"):
        parts = path.relative_to(root.parent).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if name.startswith(COMPARISONS):
            continue
        if "obspy" in _imports(ast.parse(path.read_text(encoding="utf-8")).body):
            found.add(name)
    assert found == BOUNDARY


def _blocked(code: str, *args, warn: str = "error::UserWarning") -> str:
    """What ``code`` prints in an interpreter without ObsPy."""
    head = "import sys\nsys.modules['obspy'] = None\n"
    run = subprocess.run(
        [sys.executable, "-W", warn, "-c", head + code, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    return run.stdout


def test_blocked_obspy_fails():
    """(The block of these tests: importing ObsPy raises.)"""
    with pytest.raises(AssertionError, match="import of obspy halted"):
        _blocked("import seis.core._frozen")


PROGRAMS = """
import importlib
from pathlib import Path

for name in (
    "core", "core.tables", "core.select", "core.traveltime", "io", "taup",
    "taup.compat", "citations", "warnings", "exceptions", "associate.octo",
    "associate.octo.compat", "associate.real", "associate.real.compat",
    "locate.growclust", "locate.hypodd", "locate.hypoinverse",
    "locate.nonlinloc", "source", "source.hash", "greens", "examples", "test",
):
    importlib.import_module(f"seis.{name}")

import seis.associate.octo as octo
import seis.associate.real as real
import seis.io as sio
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
import seis.source.hash as hash
from seis import citations, core, examples, greens, locate, taup

tmp = Path(sys.argv[1])
model = core.velocity.layered_model([0.0], [6000.0], [3500.0])
ex = examples.make_synthetic(model=model, n_events=8)
ex.truth.to_pickle(tmp / "truth.pickle")
sio.write_events(ex.catalog, tmp / "events.xml")
sio.write_stations(ex.inventory, tmp / "stations.xml")
sio.write_velocity_model(model, tmp / "model.csv")
model = tmp / "model.csv"
stations = sio.read_stations(tmp / "stations.xml")
tables = sio.read_events(tmp / "events.xml")
assert citations.of(hypo.locate)
assert len(taup.travel_times(tables, stations, phases=["p", "P"]))

located = hypo.locate(tables, stations, model)
mechanisms = hash.focal_mechanisms(located, stations, model)
sio.write_events(mechanisms, tmp / "mechanisms.xml")
sio.write_events(core.to_pydantic(mechanisms), tmp / "pydantic.xml")
assert len(nll.locate(tables, stations, model).origins) > len(tables.origins)
dt = locate.catalog_differential_times(located)
hdd.relocate(located, stations, model, differential_times=dt)
grow.relocate(located, stations, model, differential_times=dt, fill_cc=1.0)

store = greens.wholespace.compute(
    vp=6000.0, vs=3500.0, density=2700.0, source_depths=[5000.0, 15000.0],
    distances=[0.0, 80000.0], sampling_rate=2.0, duration=60.0,
)
source = greens.source(40.0, -120.0, 9000.0, "2024-01-01", force=[0.0, 0.0, -1e9])
records = greens.seismograms(store, source, stations, interpolation="nearest")
assert len(records) == len(core.stations.station_table(stations))
event = mechanisms.select(mechanisms.events["event_id"][:1])
greens.basis_seismograms(store, event, stations, interpolation="nearest")

picks = tables.picks.drop(columns="event_id")
speeds = 6000.0, 3500.0
found = real.associate(picks, stations, speeds, search_radius=40_000.0)
sio.write_events(found, tmp / "real.xml")
sio.write_events(octo.associate(picks, stations, model), tmp / "octo.xml")
assert not [m for m in sys.modules if m.startswith("obspy.")]
"""


def test_programs_and_quakeml(tmp_path):
    _blocked(PROGRAMS, str(tmp_path))

    cat = obspy.read_events(tmp_path / "mechanisms.xml")
    truth = pd.read_pickle(tmp_path / "truth.pickle").set_index("event_id")
    assert [e.resource_id.id for e in cat] == truth.index.tolist()
    for event in cat:
        origin, true = event.preferred_origin(), truth.loc[event.resource_id.id]
        assert origin.method_id.id == "smi:local/seis/method/hypoinverse"
        assert abs(origin.latitude - true["latitude"]) < 0.02
        assert abs(origin.longitude - true["longitude"]) < 0.02
        assert event.focal_mechanisms
    times = core.times.to_datetime64(truth["time"])
    for name in ("real.xml", "octo.xml"):
        found = core.to_tables(obspy.read_events(tmp_path / name)).origins["time"]
        late = found.to_numpy()[:, None] - times[None, :]
        assert (np.abs(late).min(axis=0) < np.timedelta64(1, "s")).all(), name


#: Reads each file into tables and writes it again, from tables and pydantic.
READS_AND_WRITES = """
import pickle
from pathlib import Path

import seis.io as sio
from seis import core

for path in Path(sys.argv[1]).glob("*.in"):
    tables = sio.read_events(path, format="quakeml")
    path.with_suffix(".pickle").write_bytes(pickle.dumps(tables))
    sio.write_events(tables, path.with_suffix(".tables"), format="quakeml")
    cat = core.to_pydantic(tables)
    sio.write_events(cat, path.with_suffix(".pydantic"), format="quakeml")
"""


def test_files_as_with_obspy(tmp_path):
    """Every kind of element, of events with ids and without (those are read
    through objects): the tables and files seis makes with ObsPy imported."""
    rich = quakeml.quakeml_bytes(rich_catalog())
    (tmp_path / "ids.in").write_bytes(rich)
    (tmp_path / "none.in").write_bytes(
        re.sub(rb'<event publicID="[^"]*"', b"<event", rich)
    )
    _blocked(READS_AND_WRITES, str(tmp_path), warn="ignore")
    for path in tmp_path.glob("*.in"):
        tables = sio.read_events(path, format="quakeml")
        blocked = pickle.loads(path.with_suffix(".pickle").read_bytes())
        # (Through ObsPy's objects: another way to the tables.)
        via = core.to_tables(quakeml.read_quakeml(path), need_origin=False)
        for name, table in tables.as_dict().items():
            pd.testing.assert_frame_equal(blocked.as_dict()[name], table)
            pd.testing.assert_frame_equal(via.as_dict()[name], table)
        for kind, cat in (("tables", tables), ("pydantic", core.to_pydantic(tables))):
            written = path.with_suffix(f".{kind}").read_bytes()
            expected = quakeml.quakeml_bytes(cat, legacy_obspy=True)
            assert without_catalog_id(written) == without_catalog_id(expected)


FORMATS = """
import seis.exceptions as se
import seis.io as sio

for call in (
    lambda: sio.write_events(None, "x", format="typo"),
    lambda: sio.read_events(b"not an event file"),
    lambda: sio.read_stations(b"not a station file"),
):
    try:
        call()
    except se.FormatError as e:
        print(e)
"""


def test_unknown_formats():
    lines = _blocked(FORMATS).splitlines()
    assert len(lines) == 3
    assert all(
        "ObsPy, which is not installed, reads and writes more" in t for t in lines
    )
    assert "unknown format 'typo'" in lines[0]


STATIONS = """
from pathlib import Path

import seis.io as sio

folder = Path(sys.argv[1])
table = sio.read_stations(folder / "in.xml")
sio.write_stations(table, folder / "out.xml")
table.to_pickle(folder / "table.pickle")
for wrong in (b"<FDSNStationXML/>", folder):
    try:
        sio.read_stations(wrong, format="stationxml")
    except ValueError as e:
        print(e)
"""


CONVERSIONS = """
import pytest
import seis
from seis import core, examples
from seis.core import times

ex = examples.load()
pydantic = core.to_pydantic(ex.catalog)
text = "<!DOCTYPE q:quakeml><q:quakeml/>"
for convert in (
    lambda: core.to_catalog(ex.catalog),
    lambda: core.to_obspy(ex.catalog),
    pydantic.to_obspy,
    ex.inventory.to_obspy,
    lambda: times.to_utcdatetimes([0]),
    lambda: seis.io.read_events(text=text),
    lambda: seis.io.read_events(text=text, format="QUAKEML"),
):
    with pytest.raises((ImportError, ValueError), match="pip install 'seis.obspy.'"):
        convert()
"""


def test_the_errors_where_obspy_is_needed():
    _blocked(CONVERSIONS)


SELF_TEST = """
from seis.test import _selftest, test

# (SeisBench needs ObsPy itself)
_selftest.CHECKS = [c for c in _selftest.CHECKS if c[0] != "SeisBench conversions"]
result = test(verbose=False)
assert (result["status"] == "ok").all(), result.to_string()
print(len(result))
"""


def test_the_self_test():
    assert int(_blocked(SELF_TEST)) == len(CHECKS) - 1


BENCHMARK = """
from seis.benchmark import run
run(["xcorr"], quick=True, out=sys.argv[1])
"""


def test_benchmarks_of_obspy_are_not_run(tmp_path):
    said = _blocked(BENCHMARK, str(tmp_path))
    assert (
        "xcorr: not run, as ObsPy is not installed (pip install 'seis[obspy]')" in said
    )
    assert not list(tmp_path.glob("*.csv"))


def test_station_tables(tmp_path):
    inventory = examples.load().inventory.to_obspy()
    channel = inventory[0][0][0]
    channel.start_date = obspy.UTCDateTime("2020-01-01T04:30:00")
    channel.end_date = obspy.UTCDateTime("2021-01-01T00:00:00.123456")
    buf = io.BytesIO()
    inventory.write(buf, format="STATIONXML")
    zoned = buf.getvalue().replace(
        b"2020-01-01T04:30:00.000000Z", b"2020-01-01T10:00:00+05:30"
    )
    assert b"+05:30" in zoned
    (tmp_path / "in.xml").write_bytes(zoned)
    errors = _blocked(STATIONS, str(tmp_path)).splitlines()
    assert errors[0].startswith("<bytes>: not StationXML: the root is not ")
    assert "ObsPy" not in errors[0]
    assert errors[1].endswith("is a directory, not a file")
    table = core.channel_table(inventory)
    assert table["start_date"][0] == pd.Timestamp("2020-01-01T04:30:00")
    read = pd.read_pickle(tmp_path / "table.pickle")
    pd.testing.assert_frame_equal(read, table)
    written = obspy.read_inventory(str(tmp_path / "out.xml"))
    pd.testing.assert_frame_equal(core.channel_table(written), table)


INVENTORY = """
import seis
from seis import core

inv = seis.read_inventory(sys.argv[1]).select(network="BW", channel="EH?")
inv.write(sys.argv[2])
print(seis.Inventory.from_table(core.channel_table(inv)))
response = inv.get_response("BW.RJOB..EHZ", "2008-01-01")
print(abs(response.spectrum([1.0]))[0] / response.sensitivity)
"""


def test_inventory(tmp_path):
    example = obspy.read_inventory()
    example.write(tmp_path / "in.xml", format="STATIONXML")
    out = _blocked(INVENTORY, str(tmp_path / "in.xml"), str(tmp_path / "out.xml"))
    counts, ratio = out.splitlines()
    assert counts == "<Inventory: 1 network, 1 station, 9 channels>"
    assert 0.9 < float(ratio) < 1.1
    part = example.select(network="BW", channel="EH?")
    assert obspy.read_inventory(tmp_path / "out.xml").networks == part.networks


THREADS = """
import pickle
import sys
import threading

import seis
from seis import core, io

with open(sys.argv[1], "rb") as f:
    pickled, quakeml = pickle.load(f)
tables = io.read_events(quakeml)
calls = [lambda: pickle.loads(pickled), lambda: core.to_catalog(tables)] * 4
start, errors = threading.Barrier(len(calls)), []

def run(call):
    start.wait()
    try:
        call()
    except Exception as e:
        errors.append(repr(e))

assert "obspy" not in sys.modules
threads = [threading.Thread(target=run, args=(call,)) for call in calls]
for t in threads:
    t.start()
for t in threads:
    t.join()
assert not errors, errors
"""


def test_first_use_from_several_threads(tmp_path):
    """The modules of ObsPy's objects do not import each other in a cycle:
    threads that enter them from either end find them whole."""
    data = quakeml.quakeml_bytes(rich_catalog(1))
    path = tmp_path / "events.pickle"
    frozen = pickle.dumps(quakeml.read_quakeml(data))
    path.write_bytes(pickle.dumps((frozen, data)))
    for _ in range(3):
        subprocess.run([sys.executable, "-c", THREADS, str(path)], check=True)
