"""Shared data of the aseis.source tests."""

from __future__ import annotations

import warnings
from functools import cache

import aseis.source as asrc
from aseis.testing import make_source_dataset

#: True parameters of the default dataset's two events.
MW = (2.5, 3.5)
FC = (8.0, 3.0)
T_STAR = 0.02


@cache
def dataset():
    """Two events at eight stations, Brune pulses of known Mw, fc and t*."""
    return make_source_dataset(n_events=2, n_stations=8, mw=MW, fc=FC, t_star=T_STAR)


@cache
def s_spectra():
    d = dataset()
    return asrc.spectra(d.catalog, d.stream)


@cache
def s_fits():
    d = dataset()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return asrc.fit_spectra(d.catalog, d.inventory, d.model, s_spectra())
