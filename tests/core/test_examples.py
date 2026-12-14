"""The example datasets the documentation uses."""

import pytest

import aseis.growclust
import aseis.hash
import aseis.hypodd
import aseis.hypoinverse
import aseis.nonlinloc
from aseis import examples


def test_names():
    assert examples.names() == ("synthetic",)


def test_unknown_name():
    with pytest.raises(ValueError, match="unknown example 'nope'"):
        examples.load("nope")


def test_synthetic_has_everything_the_programs_take():
    ex = examples.load()
    assert len(ex.catalog) == 12 == len(ex.truth)
    assert len(ex.inventory[0]) == 16
    assert set(ex.differential_times["kind"]) == {"ct"}
    assert set(ex.differential_times["phase"]) == {"P", "S"}


def test_loads_are_independent():
    first, second = examples.load(), examples.load()
    vp = second.model.vp[0]
    first.catalog.events.clear()
    first.model.vp[0] += 1.0
    assert len(second.catalog) == 12
    assert second.model.vp[0] == vp
    assert examples.load().model.vp[0] == vp


def test_every_program_runs_on_the_synthetic_example():
    ex = examples.load()
    located = aseis.hypoinverse.locate(ex.catalog, ex.inventory, ex.model)
    assert all(e.preferred_origin().method_id for e in located)
    assert aseis.nonlinloc.locate(ex.catalog, ex.inventory, ex.model)
    mechanisms = aseis.hash.focal_mechanisms(located, ex.inventory, ex.model)
    assert all(e.preferred_focal_mechanism() for e in mechanisms)
    assert aseis.growclust.relocate(
        located, ex.inventory, ex.differential_times, ex.model
    )
    assert aseis.hypodd.relocate(
        located, ex.inventory, ex.model, catalog_dt=ex.differential_times
    )
