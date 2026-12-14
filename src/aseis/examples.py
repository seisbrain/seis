"""
Example datasets for trying out the programs.

Every program page of the documentation starts from one of these::

    import aseis.hypoinverse
    from aseis import examples

    ex = examples.load()
    located = aseis.hypoinverse.locate(ex.catalog, ex.inventory, ex.model)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import pandas as pd
from obspy import Catalog, Inventory

from aseis.core.relative import catalog_differential_times
from aseis.core.velocity import VelocityModel
from aseis.testing import make_synthetic_dataset

__all__ = ["Example", "load", "names"]


@dataclass
class Example:
    """
    An example dataset: everything the programs take.

    Attributes
    ----------
    catalog
        ObsPy catalog with P and S picks (P with polarities) and starting
        origins a few km from the true locations.
    inventory
        ObsPy inventory with the station coordinates.
    model
        1D velocity model the picks were computed in.
    differential_times
        Catalog differential times between event pairs, for GrowClust and
        HypoDD (:func:`aseis.core.relative.catalog_differential_times`).
    truth
        The true event locations, origin times and mechanism, one row per
        event.
    """

    catalog: Catalog
    inventory: Inventory
    model: VelocityModel
    differential_times: pd.DataFrame
    truth: pd.DataFrame


def _synthetic() -> Example:
    data = make_synthetic_dataset(n_events=12, n_stations=16, seed=3)
    return Example(
        catalog=data.catalog,
        inventory=data.inventory,
        # The dataset's model is the shared aseis.testing.DEFAULT_MODEL; copy
        # it so changing one example's model cannot change another's.
        model=copy.deepcopy(data.model),
        differential_times=catalog_differential_times(data.catalog),
        truth=data.truth,
    )


_DATASETS = {"synthetic": _synthetic}


def names() -> tuple[str, ...]:
    """The names of the example datasets."""
    return tuple(_DATASETS)


def load(name: str = "synthetic") -> Example:
    """
    Load an example dataset.

    ``"synthetic"`` (the default): 12 events near 40°N 120°W recorded at 16
    stations, with exact first-arrival picks in a four-layer model and a
    known double-couple mechanism (strike 30°, dip 60°, rake 90°). Each
    call returns new objects, so they can be changed freely.
    """
    try:
        make = _DATASETS[name]
    except KeyError:
        raise ValueError(
            f"unknown example {name!r}; choose one of {list(_DATASETS)}"
        ) from None
    return make()
