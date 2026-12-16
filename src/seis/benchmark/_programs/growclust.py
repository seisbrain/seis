"""GrowClust: `relocate` against the original GrowClust (Fortran 90) on
the same catalog, differential times and model."""

from __future__ import annotations

import numpy as np

import seis.locate as locate
import seis.locate.growclust as grow
import seis.test.reference.growclust.core as reference
from seis.benchmark._harness import Case, timed
from seis.benchmark._programs import _data

TITLE = "GrowClust"
SHORT = "GrowClust"
ORIGINAL = "GrowClust 1.x (Fortran 90)"
CASES = {
    "relocate": Case("events", (30, 100, 300), quick=(30, 100), realistic=300),
    "bootstrap": Case(
        "events", (30, 100), quick=(30,), realistic=100, label="10 bootstrap resamples"
    ),
}
BOOTSTRAP = {"relocate": None, "bootstrap": 10}


def missing() -> str | None:
    return _data.missing_programs("growclust")


def _differential_times(size):
    """The oracle test's: catalog differential times with 3 ms of noise
    and correlations uniform in [0.5, 1]."""
    ds = _data.events(size, cluster=True)
    dts = locate.catalog_differential_times(ds.catalog)
    rng = np.random.default_rng(0)
    dts["dt"] = (dts["dt"] + rng.normal(0, 0.003, len(dts))).round(5)
    dts["cc"] = rng.uniform(0.5, 1.0, len(dts)).round(4)
    return dts


def setup(case, size):
    ds = _data.events(size, cluster=True)
    dts = _data.cached(f"growclust-dt-{size}", lambda: _differential_times(size))
    return ds, dts


def run_seis(case, inputs, threads):
    ds, dts = inputs
    targets = [(grow.core, "travel_time_tables"), (grow.core, "relocate_arrays")]
    with timed(*targets) as engine:
        grow.relocate(
            ds.catalog,
            ds.inventory,
            ds.model,
            differential_times=dts,
            n_bootstrap=BOOTSTRAP[case],
        )
    return {"engine": engine[0]}


def run_original(case, inputs, threads):
    ds, dts = inputs
    with timed((reference, "run_program")) as native:
        reference.relocate(
            ds.catalog,
            ds.inventory,
            ds.model,
            differential_times=dts,
            n_bootstrap=BOOTSTRAP[case],
        )
    return {"native": native[0]}
