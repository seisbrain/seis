"""Shared data of the seis.source tests."""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from shared import source_example

import seis
from seis import source
from seis.core import tables as T

#: True parameters of the default dataset's two events.
MW = (2.5, 3.5)
FC = (8.0, 3.0)
T_STAR = 0.02


@cache
def dataset():
    """Two events at eight stations, Brune pulses of known Mw, fc and t*."""
    return source_example(n_events=2, n_stations=8, mw=MW, fc=FC, t_star=T_STAR)


@cache
def s_spectra():
    d = dataset()
    return source.spectra(d.catalog, d.stream)


def labels(spectra: seis.Patch, name: str) -> np.ndarray:
    """A coordinate of spectra, text as an array of objects."""
    return np.asarray(spectra.get_array(name))


def with_coords(spectra: seis.Patch, **changes) -> seis.Patch:
    """The spectra with other coordinates, or without one (None)."""
    on = spectra.coords.dim_map
    coords = {k: (on[k], c) for k, c in spectra.coords.items()} | changes
    coords = {k: c for k, c in coords.items() if c is not None}
    return seis.Patch(spectra.data, coords, spectra.dims, dict(spectra.attrs))


def assert_same_spectra(got: seis.Patch, want: seis.Patch) -> None:
    """The same samples, labels and attrs, NaN where the other is NaN, but for
    the ``spectrum``, the place among the spectra a selection was taken of."""
    for name in ("phase", "data_units"):
        assert got.attrs[name] == want.attrs[name]
    assert got.dims == want.dims and got.coords.dim_map == want.coords.dim_map
    np.testing.assert_array_equal(got.data, want.data)
    for name in set(want.coords) - {"spectrum"}:
        np.testing.assert_array_equal(labels(got, name), labels(want, name), name)


@cache
def s_fits():
    d = dataset()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return source.fit_spectra(d.catalog, d.inventory, d.model, s_spectra())


def s_pick(catalog, tr) -> UTCDateTime:
    """The S pick of the trace's station in its record."""
    picks = T.to_tables(catalog).picks
    picks = picks[(picks["station"] == tr.stats.station) & (picks["phase_hint"] == "S")]
    (time,) = (
        t
        for t in map(pd.Timestamp, picks["time"])
        if tr.stats.starttime.ns <= t.value <= tr.stats.endtime.ns
    )
    return UTCDateTime(ns=time.value)
