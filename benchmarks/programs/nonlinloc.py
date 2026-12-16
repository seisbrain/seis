"""NonLinLoc: `locate` (travel-time grids and oct-tree search) against
Vel2Grid, Grid2Time and NLLoc on the same catalog, search volume and
projection."""

from __future__ import annotations

import tempfile
from pathlib import Path

import seis.locate.nonlinloc as nll
import seis.test.reference.nonlinloc.core as reference
from benchmarks.harness import Case, timed
from benchmarks.programs import _data

TITLE = "NonLinLoc"
SHORT = "NonLinLoc"
ORIGINAL = "NonLinLoc 7.1.07 (C): Vel2Grid, Grid2Time, NLLoc"
#: The search grid comes from the original's control file (`setup`).
NEEDS_ORIGINAL = True
CASES = {
    "locate": Case("events", (10, 30, 100, 300), quick=(10, 30), realistic=100),
}

#: The binding functions that do the work: grids and the search.
ENGINE = ("model_grid", "vel2grid", "grid2time", "locate")


def missing() -> str | None:
    return _data.missing_programs("Vel2Grid", "Grid2Time", "NLLoc")


def _search(size):
    """The projection and search grid of the original's control file for
    this catalog, so that both search the same volume."""
    ds = _data.events(size)
    with tempfile.TemporaryDirectory() as wd:
        reference.locate(ds.catalog, ds.inventory, ds.model, workdir=wd)
        inputs = nll.io.read_control_inputs(Path(wd) / "nll_P.in")
    return inputs["projection"], inputs["locate"]["search_grid"]


def setup(case, size):
    ds = _data.events(size)
    projection, search_grid = _data.cached(f"nll-search-{size}", lambda: _search(size))
    return ds, projection, search_grid


def run_seis(case, inputs, threads):
    ds, projection, search_grid = inputs
    targets = [(nll.core._nll, name) for name in ENGINE]
    with timed(*targets) as engine:
        nll.locate(
            ds.catalog,
            ds.inventory,
            ds.model,
            projection=projection,
            search_grid=search_grid,
        )
    return {"engine": engine[0]}


def run_original(case, inputs, threads):
    ds = inputs[0]
    with timed((reference, "run_program")) as native:
        reference.locate(ds.catalog, ds.inventory, ds.model)
    return {"native": native[0]}
