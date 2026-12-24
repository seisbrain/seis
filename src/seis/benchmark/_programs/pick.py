"""Pickers: those of `seis.pick`, without the tables and patches that it makes of
what they find, against ObsPy's triggers and pickers (``obspy.signal.trigger``)
and FilterPicker 1.1.0 (PyPI ``filterpicker``), through the oracle wrappers of
the differential tests (``seis.test.reference.pick``: the same parameters,
converted to each one's units). seis takes all traces in one call (in
parallel); the originals loop over them."""

from __future__ import annotations

import numpy as np

import seis.test.reference.pick.core as reference
from seis._seis import pick as _pick
from seis.benchmark._harness import Case

TITLE = "Pickers"
SHORT = "ObsPy"
ORIGINAL = "ObsPy 1.5.2 (C) and FilterPicker 1.1.0 (Python)"
SHORT_BY_CASE = {"filterpicker": "FilterPicker"}
RATE = 100.0
NPTS = 360_000  # one hour at 100 Hz


def _case(label):
    return Case("traces", (1, 10, 100, 300), quick=(1, 10), realistic=100, label=label)


CASES = {
    "filterpicker": Case(
        "traces", (1, 3, 10, 30), quick=(1,), realistic=10, label="FilterPicker"
    ),
    "classic": _case("classic STA/LTA"),
    "recursive": _case("recursive STA/LTA"),
    "baer": _case("Baer-Kradolfer"),
    "ar_aic": Case(
        "stations", (1, 10, 100), quick=(1, 10), realistic=100, label="AR-AIC"
    ),
}


def missing_case(case) -> str | None:
    if case == "filterpicker" and not reference.have_filterpicker110():
        return "filterpicker is not installed (pip install filterpicker==1.1.0)"
    return None


def setup(case, size):
    """``size`` traces (``ar_aic``: stations of three) of an hour of
    noise with an onset every 10 minutes."""
    rng = np.random.default_rng(0)
    n = 3 * size if case == "ar_aic" else size
    data = rng.standard_normal((n, NPTS))
    t = np.arange(NPTS) / RATE
    for start in range(60, 3600, 600):
        on = (t >= start) & (t < start + 20)
        burst = 8 * np.sin(2 * np.pi * 5 * t[on]) * np.exp(-(t[on] - start) / 4)
        data[:, on] += burst
    return data


def run_seis(case, data, threads):
    rate = np.full(len(data), RATE)
    if case == "filterpicker":
        _pick.filterpicker(data, rate, characteristic=True)
    elif case == "baer":
        _pick.baer(data, rate, characteristic=True)
    elif case == "ar_aic":
        _pick.ar_aic(data[0::3], data[1::3], data[2::3], rate[0::3])
    else:
        _pick.characteristic(data, rate, case)


def run_original(case, data, threads):
    # The results are kept until the end, as seis returns them all at once.
    kept: list = []
    if case == "filterpicker":
        kept.extend(reference.filterpicker110(x, RATE) for x in data)
    elif case == "baer":
        kept.extend(reference.baer(x, RATE) for x in data)
    elif case == "ar_aic":
        triples = zip(data[0::3], data[1::3], data[2::3], strict=True)
        kept.extend(reference.ar_aic(z, n, e, RATE) for z, n, e in triples)
    else:
        kept.extend(reference.characteristic(x, RATE, case) for x in data)
