"""HASH: `focal_mechanisms` against HASH v1.2 (the ``hash_seis`` driver
of its Fortran routines) on the same catalog and model."""

from __future__ import annotations

import seis.source.hash as shash
import seis.test.reference.hash.core as reference
from benchmarks.harness import Case, timed
from benchmarks.programs import _data

TITLE = "HASH"
SHORT = "HASH"
ORIGINAL = "HASH v1.2 (Fortran 77)"
CASES = {
    "focal_mechanisms": Case(
        "events", (10, 100, 300, 1000), quick=(10, 100), realistic=300
    ),
}


def missing() -> str | None:
    return _data.missing_programs("hash_seis")


def setup(case, size):
    ds = _data.events(size)
    return ds.catalog, ds.inventory, ds.model


def run_seis(case, inputs, threads):
    with timed((shash.core, "focal_mechanisms_arrays")) as engine:
        shash.focal_mechanisms(*inputs)
    return {"engine": engine[0]}


def run_original(case, inputs, threads):
    with timed((reference, "run_program")) as native:
        reference.focal_mechanisms(*inputs)
    return {"native": native[0]}
