"""Instrument responses and StationXML: `remove_response` and
`read_inventory` of seis against ObsPy's, on networks built from two of
ObsPy's bundled 100 Hz responses (GeoNet ``RESP.NZ.CRLZ.10.HHZ``, four FIR
stages, and ``RESP.XX.NR008..HHZ.130.1.100``, eleven), each channel with
its own calibration (the sensor gain and the sensitivity scaled by 0.95 to
1.05), as a real network: every channel has a distinct response, and the
datalogger stages repeat. ``crates/seis-response/benches`` and
``crates/seis-stationxml/benches`` time more with these generators."""

from __future__ import annotations

import copy
import os
import warnings
from pathlib import Path

import numpy as np
import obspy
from obspy.core.inventory import Channel, Inventory, Network, Site, Station

import seis
from seis.benchmark._harness import Case
from seis.benchmark._programs import _data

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
T0 = obspy.UTCDateTime(2024, 1, 1)
TEMPLATES = (
    "signal/tests/data/RESP.NZ.CRLZ.10.HHZ",
    "io/xseed/tests/data/RESP.XX.NR008..HHZ.130.1.100",
)


def _templates() -> list:
    base = Path(obspy.__file__).parent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [
            obspy.read_inventory(str(base / p))[0][0][0].response for p in TEMPLATES
        ]


def _calibrated(template, rng):
    response = copy.deepcopy(template)
    factor = rng.uniform(0.95, 1.05)
    response.response_stages[0].stage_gain *= factor
    response.instrument_sensitivity.value *= factor
    return response


def response_inventory(n: int) -> Inventory:
    """Network XX of ``n`` stations ``S0000``... with one channel
    ``00.HHZ`` each."""
    templates = _templates()
    rng = np.random.default_rng(42)
    stations = []
    for i in range(n):
        cha = Channel("HHZ", "00", 0.0, 0.0, 0.0, 0.0, sample_rate=100.0)
        cha.start_date = obspy.UTCDateTime(2010, 1, 1)
        cha.response = _calibrated(templates[i % 2], rng)
        sta = Station(f"S{i:04d}", 0.0, 0.0, 0.0, site=Site(name=f"site {i}"))
        sta.channels.append(cha)
        stations.append(sta)
    return Inventory([Network("XX", stations=stations)], source="seis benchmark")


def response_stream(n: int, npts: int) -> obspy.Stream:
    """int32 noise of ``npts`` samples at 100 Hz on each channel of
    `response_inventory` (``n``)."""
    rng = np.random.default_rng(0)
    return obspy.Stream(
        [
            obspy.Trace(
                (rng.standard_normal(npts) * 1000).astype(np.int32),
                header={
                    "network": "XX",
                    "station": f"S{i:04d}",
                    "location": "00",
                    "channel": "HHZ",
                    "sampling_rate": 100.0,
                    "starttime": T0,
                },
            )
            for i in range(n)
        ]
    )


def write_stationxml(stations: int, path) -> None:
    """A StationXML file of ``stations`` stations at random places (100 per
    network), each with two epochs of three channels."""
    templates = _templates()
    rng = np.random.default_rng(42)
    networks: dict[str, Network] = {}
    epochs = [
        (obspy.UTCDateTime(2010, 1, 1), obspy.UTCDateTime(2019, 12, 31, 23, 59, 59)),
        (obspy.UTCDateTime(2020, 1, 1), None),
    ]
    for i in range(stations):
        code = f"X{i // 100}"
        net = networks.setdefault(code, Network(code=code))
        sta = Station(
            code=f"S{i:04d}",
            latitude=rng.uniform(-60, 60),
            longitude=rng.uniform(-180, 180),
            elevation=100.0,
            site=Site(name=f"site {i}"),
        )
        for start, end in epochs:
            for comp, az, dip in (("Z", 0, -90), ("N", 0, 0), ("E", 90, 0)):
                sta.channels.append(
                    Channel(
                        code="HH" + comp,
                        location_code="00",
                        latitude=sta.latitude,
                        longitude=sta.longitude,
                        elevation=100.0,
                        depth=0.0,
                        azimuth=az,
                        dip=dip,
                        sample_rate=100.0,
                        start_date=start,
                        end_date=end,
                        response=_calibrated(templates[i % 2], rng),
                    )
                )
        net.stations.append(sta)
    inv = Inventory(networks=list(networks.values()), source="seis synthetic")
    inv.write(str(path), format="STATIONXML")


def _xml(size):
    path = os.path.join(os.environ.get("SEIS_BENCH_CACHE", "."), f"inv-{size}.xml")
    write_stationxml(size, path)
    return path


def setup(case, size):
    if case == "remove_response":
        stream, inventory = response_stream(size, NPTS), response_inventory(size)
        mine = seis.Inventory.from_obspy(inventory)
        return (mine, inventory), seis.spool(stream), stream
    path = _data.cached(f"inventory-xml-{size}", lambda: _xml(size))
    trace = _trace(obspy.read_inventory(path).get_contents()["channels"][0])
    return (path, path), seis.spool(trace), trace


def prepare(case, inputs, impl):
    (mine, theirs), spool, stream = inputs  # (inventories, or a file's path)
    return (mine, spool) if impl == "seis" else (theirs, stream.copy())


def _trace(channel) -> obspy.Trace:
    net, sta, loc, cha = channel.split(".")
    header = {"network": net, "station": sta, "location": loc, "channel": cha}
    header.update(sampling_rate=100.0, starttime=obspy.UTCDateTime(2021, 1, 1))
    return obspy.Trace(np.random.default_rng(0).standard_normal(6000), header=header)


def run_seis(case, inputs, threads):
    if case == "remove_response":
        inventory, spool = inputs
        _data.read_samples(spool.remove_response(inventory, **RESPONSE))
    elif case == "read":
        seis.read_inventory(inputs[0])
    else:
        path, spool = inputs
        _data.read_samples(spool.remove_response(seis.read_inventory(path), **RESPONSE))


def run_original(case, inputs, threads):
    if case == "remove_response":
        inventory, stream = inputs
        stream.remove_response(inventory, **RESPONSE)
    elif case == "read":
        obspy.read_inventory(inputs[0])
    else:
        path, trace = inputs
        trace.remove_response(obspy.read_inventory(path), **RESPONSE)
