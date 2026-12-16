"""Octo: the drop-in `OctoAssociator` of seis (`seis.associate.octo.compat`)
against ``pyocto==0.2.2`` on the same synthetic picks (the generator of
``crates/seis-octo/benches/compare.py``, after PyOcto's own benchmark),
both through PyOcto's API."""

from __future__ import annotations

import importlib.metadata
import os

from benchmarks.harness import Case, load_script
from benchmarks.programs import _data
from seis.associate.octo import compat

TITLE = "Octo"
SHORT = "PyOcto"
ORIGINAL = "pyocto 0.2.2 (C++, threaded)"
ORIGINAL_THREADED = True
CASES = {
    "0d": Case(
        "events", (250, 1000, 4000), quick=(250,), realistic=1000, label="0D model"
    ),
    "1d": Case(
        "events", (250, 1000, 4000), quick=(250,), realistic=1000, label="1D model"
    ),
}
NETWORK = "shallow"
NOISE = 0.5


def _compare():
    return load_script("crates/seis-octo/benches/compare.py", "pyocto_compare")


def missing() -> str | None:
    try:
        version = importlib.metadata.version("pyocto")
    except importlib.metadata.PackageNotFoundError:
        return "pyocto is not installed (pip install pyocto==0.2.2)"
    return None if version == "0.2.2" else f"pyocto {version} is not 0.2.2"


def _inputs(size):
    compare = _compare()
    table = compare._table()
    path = os.path.join(os.environ.get("SEIS_BENCH_CACHE", "."), "table.pyocto")
    table.write(path)
    stations, picks = compare.generate(NETWORK, size, NOISE, seed=size, table=table)
    return stations, picks[["station", "phase", "time"]], path


def setup(case, size):
    return _data.cached(f"pyocto-{size}", lambda: _inputs(size))


def prepare(case, inputs, impl):
    """The velocity model, made untimed; the associator is built in the
    timed call."""
    stations, picks, path = inputs
    compare = _compare()
    module = compat if impl == "seis" else __import__("pyocto")
    xlim, ylim = compare._limits(stations)
    config = dict(compare.CONFIG[NETWORK], xlim=xlim, ylim=ylim)
    if case == "0d":
        m = compare.MODEL_0D[NETWORK]
        model = module.VelocityModel0D(
            m["p_velocity"], m["s_velocity"], m["tolerance"], m["cutoff"]
        )
    else:
        m = compare.MODEL_1D[NETWORK]
        model = module.VelocityModel1D(path, m["tolerance"], m["cutoff"])
    return config, model, module, stations, picks


def run_seis(case, inputs, threads):
    config, model, module, stations, picks = inputs
    module.OctoAssociator(velocity_model=model, **config).associate(picks, stations)


def run_original(case, inputs, threads):
    config, model, module, stations, picks = inputs
    associator = module.OctoAssociator(
        velocity_model=model, n_threads=threads, **config
    )
    associator.associate(picks, stations)
