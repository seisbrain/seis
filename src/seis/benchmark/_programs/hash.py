"""HASH: `focal_mechanisms` against HASH v1.2 (the ``hash_seis`` driver
of its Fortran routines) on the same catalog and model."""

from __future__ import annotations

from unittest import mock

import seis.source.hash as ahash
import seis.test.reference.hash.core as reference
from seis.benchmark._harness import Case, timed
from seis.benchmark._programs import _data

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
    with timed(
        (ahash.core, "focal_mechanisms_arrays"), (ahash.core, "takeoff_table")
    ) as engine:
        ahash.focal_mechanisms(*inputs)
    return {"engine": engine[0]}


def run_original(case, inputs, threads):
    # The driver prints no acceptable planes (seis returns none either);
    # the limit changes only the output, not the search.
    with (
        mock.patch.object(reference, "MAX_OUTPUT", 0),
        timed((reference, "run_program")) as native,
    ):
        reference.focal_mechanisms(*inputs)
    return {"native": native[0]}
