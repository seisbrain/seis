"""Time ``aseis.read_inventory`` and its lazy inventory against ObsPy.

Usage::

    python crates/aseis-stationxml/benches/bench_vs_obspy.py [--repeat 3]
        [--stations 334] [FILE ...]

Without files, a synthetic network is written to a temporary directory:
``--stations`` stations, each with two epochs of three channels whose
responses are two of ObsPy's bundled 100 Hz responses (GeoNet
``RESP.NZ.CRLZ.10.HHZ`` and ``RESP.XX.NR008..HHZ.130.1.100``, four and
eleven FIR stages), each channel with its own calibration (334 stations:
85 MB, 2004 channel epochs). Every measurement runs in a fresh process,
for ObsPy, aseis on one thread (``RAYON_NUM_THREADS=1``) and aseis on all
threads, and prints the best of ``--repeat`` wall-clock times (seconds)
as a Markdown table:

- ``read``: ``read_inventory(file)``;
- ``first removal``: reading and then ``remove_response`` of one minute
  of one channel (ObsPy's ``Trace``, or ``aseis.Trace``);
- ``select``: ``select(station="S00*")`` and ``get_contents()`` of it;
- ``100 get_response``: one lookup for each of 100 channels;
- ``pickle``: ``pickle.loads(pickle.dumps(inv))`` (and its size, MB);
- ``deepcopy``: ``copy.deepcopy(inv)``;
- ``memory``: the growth of the peak resident set size while reading
  (MB; Linux and macOS).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import obspy

TEMPLATES = (
    "signal/tests/data/RESP.NZ.CRLZ.10.HHZ",
    "io/xseed/tests/data/RESP.XX.NR008..HHZ.130.1.100",
)


def make_inventory(stations: int, path: str) -> None:
    from obspy.core.inventory import Channel, Inventory, Network, Site, Station

    base = Path(obspy.__file__).parent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        templates = [
            obspy.read_inventory(str(base / p))[0][0][0].response for p in TEMPLATES
        ]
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
                r = copy.deepcopy(templates[i % 2])
                factor = rng.uniform(0.95, 1.05)
                r.response_stages[0].stage_gain *= factor
                r.instrument_sensitivity.value *= factor
                cha = Channel(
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
                    response=r,
                )
                sta.channels.append(cha)
        net.stations.append(sta)
    inv = Inventory(networks=list(networks.values()), source="aseis synthetic")
    inv.write(path, format="STATIONXML")


def best(f, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times)


def peak_rss_mb() -> float:
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1 << 20 if sys.platform == "darwin" else 1 << 10)


def worker(kind: str, path: str, repeat: int) -> dict:
    """The measurements of ``kind`` (``"obspy"`` or ``"aseis"``)."""
    import aseis

    warnings.simplefilter("ignore")
    if kind == "obspy":
        read, trace_class = obspy.read_inventory, obspy.Trace
    else:
        read, trace_class = aseis.read_inventory, aseis.Trace
    before = peak_rss_mb() if sys.platform != "win32" else float("nan")
    inv = read(path)
    after = peak_rss_mb() if sys.platform != "win32" else float("nan")
    out = {"memory": after - before}
    out["read"] = best(lambda: read(path), repeat)
    ids = []
    with warnings.catch_warnings():
        for c in obspy.read_inventory(path).get_contents()["channels"]:
            if c not in ids:
                ids.append(c)
    t = obspy.UTCDateTime(2021, 1, 1)

    def first_removal():
        tr = trace_class(np.random.default_rng(0).standard_normal(6000))
        net, sta, loc, cha = ids[0].split(".")
        header = {"network": net, "station": sta, "location": loc, "channel": cha}
        tr.stats.update({**header, "sampling_rate": 100.0, "starttime": t})
        tr.remove_response(read(path), output="VEL", water_level=60)

    out["first removal"] = best(first_removal, repeat)
    fresh = read(path)
    out["select"] = best(lambda: fresh.select(station="S00*").get_contents(), repeat)
    some = ids[:: max(1, len(ids) // 100)][:100]

    def lookups():
        for i in some:
            with contextlib.suppress(Exception):
                fresh.get_response(i, t)

    out["100 get_response"] = best(lookups, repeat)
    out["pickle"] = best(lambda: pickle.loads(pickle.dumps(inv)), repeat)
    out["pickle MB"] = len(pickle.dumps(inv)) / 1e6
    out["deepcopy"] = best(lambda: copy.deepcopy(inv), repeat)
    return out


def run(kind: str, path: str, repeat: int, threads: str | None) -> dict:
    env = dict(os.environ)
    if threads:
        env["RAYON_NUM_THREADS"] = threads
    code = (
        f"import sys, json; sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from bench_vs_obspy import worker\n"
        f"print(json.dumps(worker({kind!r}, {path!r}, {repeat})))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--stations", type=int, default=334)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        files = list(args.files)
        if not files:
            path = os.path.join(tmp, "synthetic.xml")
            make_inventory(args.stations, path)
            files = [path]
        for path in files:
            size = os.path.getsize(path) / 1e6
            print(f"\n{os.path.basename(path)} ({size:.3g} MB)\n")
            results = {
                "ObsPy": run("obspy", path, args.repeat, None),
                "aseis, 1 thread": run("aseis", path, args.repeat, "1"),
                "aseis": run("aseis", path, args.repeat, None),
            }
            names = list(results)
            print("| | " + " | ".join(names) + " | speedup |")
            print("|---|" + "---:|" * (len(names) + 1))
            for key in results["ObsPy"]:
                row = [results[n][key] for n in names]
                ratio = ""
                if key not in ("memory", "pickle MB") and row[-1] > 0:
                    r = row[0] / row[-1]
                    ratio = f"{r:.0f}x" if r >= 10 else f"{r:.1f}x"
                print(
                    f"| {key} | "
                    + " | ".join(f"{v:.3g}" for v in row)
                    + f" | {ratio} |"
                )


if __name__ == "__main__":
    main()
