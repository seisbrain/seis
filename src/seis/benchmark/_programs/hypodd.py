"""HypoDD: catalog differential times (ph2dt) and `relocate` (hypoDD)
against the original binaries, run as black boxes, on the same catalog.
The HypoDD rewrite is clean-room: the originals are only run."""

from __future__ import annotations

import seis.locate.hypodd as hdd
import seis.test.reference.hypodd.core as reference
from seis.benchmark._harness import Case, timed
from seis.benchmark._programs import _data

TITLE = "HypoDD"
SHORT = "HypoDD"
ORIGINAL = "ph2dt and hypoDD (Fortran), run as black boxes"
CASES = {
    "relocate": Case("events", (30, 100, 300, 1000), quick=(30, 100), realistic=300),
}
ENGINE = ("ph2dt_differential_times_arrays", "relocate_arrays")


def missing() -> str | None:
    return _data.missing_programs("ph2dt", "hypoDD")


def setup(case, size):
    ds = _data.events(size, n_stations=30, cluster=True)
    return ds.catalog, ds.inventory, ds.model


def run_seis(case, inputs, threads):
    with timed(*[(hdd.core, name) for name in ENGINE]) as engine:
        dts = hdd.ph2dt_differential_times(*inputs[:2])
        hdd.relocate(*inputs, differential_times=dts)
    return {"engine": engine[0]}


def run_original(case, inputs, threads):
    with timed((reference, "run_program")) as native:
        reference.relocate(*inputs)
    return {"native": native[0]}
