"""Hypoinverse: `locate` against hyp2000 1.41 on the same catalog."""

from __future__ import annotations

import seis.locate.hypoinverse as hypo
import seis.test.reference.hypoinverse.core as reference
from seis.benchmark._harness import Case, timed
from seis.benchmark._programs import _data

TITLE = "Hypoinverse"
SHORT = "hyp2000"
ORIGINAL = "hyp2000 1.41 (Fortran)"
CASES = {
    "locate": Case("events", (10, 100, 1000, 3000), quick=(10, 100), realistic=1000),
}


def missing() -> str | None:
    return _data.missing_programs("hyp2000")


def setup(case, size):
    ds = _data.events(size)
    return ds.catalog, ds.inventory, ds.model


def run_seis(case, inputs, threads):
    with timed((hypo.core, "locate_arrays")) as engine:
        hypo.locate(*inputs)
    return {"engine": engine[0]}


def run_original(case, inputs, threads):
    with timed((reference, "run_program")) as native:
        reference.locate(*inputs)
    return {"native": native[0]}
