"""Instrument responses and StationXML: `remove_response` and
`read_inventory` of aseis against ObsPy's, on the networks of
``crates/aseis-response/benches/bench_vs_obspy.py`` and
``crates/aseis-stationxml/benches/bench_vs_obspy.py`` (two of ObsPy's
bundled responses, each channel with its own calibration)."""

from __future__ import annotations

import os

import numpy as np
import obspy

import aseis
import aseis.waveform as wf
from benchmarks.harness import Case, load_script
from benchmarks.programs import _data

TITLE = "Inventory"
SHORT = "ObsPy"
ORIGINAL = "ObsPy 1.5.2 (evalresp in C, lxml)"
CASES = {
    "remove_response": Case(
        "traces", (1, 10, 100), quick=(1,), realistic=100, label="remove_response"
    ),
    "read": Case(
        "stations",
        (10, 30, 100, 334),
        quick=(10,),
        realistic=334,
        label="read StationXML",
    ),
    "first_removal": Case(
        "stations",
        (10, 30, 100, 334),
        quick=(10,),
        realistic=334,
        label="read, remove one response",
    ),
}
RESPONSE = {"output": "VEL", "water_level": 60.0}
NPTS = 360_000


def _script(name):
    return load_script(
        f"crates/aseis-{name}/benches/bench_vs_obspy.py", f"{name}_bench"
    )


def _xml(size):
    path = os.path.join(os.environ.get("ASEIS_BENCH_CACHE", "."), f"inv-{size}.xml")
    _script("stationxml").make_inventory(size, path)
    return path


def setup(case, size):
    if case == "remove_response":
        bench = _script("response")
        stream = bench.make_stream(size, NPTS)
        return bench.make_inventory(size), stream, wf.from_obspy(stream)
    path = _data.cached(f"inventory-xml-{size}", lambda: _xml(size))
    channel = obspy.read_inventory(path).get_contents()["channels"][0]
    return path, channel


def prepare(case, inputs, impl):
    if case != "remove_response":
        return inputs
    inventory, obspy_stream, aseis_stream = inputs
    return inventory, (aseis_stream if impl == "aseis" else obspy_stream).copy()


def _first_removal(read, trace_class, path, channel):
    net, sta, loc, cha = channel.split(".")
    header = {"network": net, "station": sta, "location": loc, "channel": cha}
    tr = trace_class(np.random.default_rng(0).standard_normal(6000))
    tr.stats.update({**header, "sampling_rate": 100.0})
    tr.stats.starttime = obspy.UTCDateTime(2021, 1, 1)
    tr.remove_response(read(path), **RESPONSE)


def run_aseis(case, inputs, threads):
    if case == "remove_response":
        inventory, stream = inputs
        stream.remove_response(inventory, inplace=True, **RESPONSE)
    elif case == "read":
        aseis.read_inventory(inputs[0])
    else:
        _first_removal(aseis.read_inventory, aseis.Trace, *inputs)


def run_original(case, inputs, threads):
    if case == "remove_response":
        inventory, stream = inputs
        stream.remove_response(inventory, **RESPONSE)
    elif case == "read":
        obspy.read_inventory(inputs[0])
    else:
        _first_removal(obspy.read_inventory, obspy.Trace, *inputs)
