"""Shared data of the seis.source tests."""

from __future__ import annotations

import warnings
from functools import cache

from seis import source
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
