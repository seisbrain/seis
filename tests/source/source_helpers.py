"""Shared data of the seis.source tests."""

from __future__ import annotations

import warnings
from functools import cache

import pandas as pd
from obspy import UTCDateTime

from seis import source
from seis.core import tables as T
from seis.examples import make_source

#: True parameters of the default dataset's two events.
MW = (2.5, 3.5)
FC = (8.0, 3.0)
T_STAR = 0.02


@cache
def dataset():
    """Two events at eight stations, Brune pulses of known Mw, fc and t*."""
    return make_source(n_events=2, n_stations=8, mw=MW, fc=FC, t_star=T_STAR)


@cache
def s_spectra():
    d = dataset()
    return source.spectra(d.catalog, d.stream)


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
