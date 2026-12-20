"""Shared data for the seis.inventory tests: ObsPy's bundled responses,
synthetic responses of every stage type and spectrum comparisons."""

from __future__ import annotations

import functools
import glob
import os
import warnings

import numpy as np
import obspy
import pytest
import shared
from obspy import UTCDateTime, read_inventory
from obspy.core.inventory import Channel, Inventory, Network, Station
from obspy.core.inventory.response import (
    CoefficientsTypeResponseStage,
    FIRResponseStage,
    InstrumentSensitivity,
    PolesZerosResponseStage,
    PolynomialResponseStage,
    Response,
    ResponseListElement,
    ResponseListResponseStage,
    ResponseStage,
)

import seis
from seis.warnings import ResponseWarning

OBSPY = os.path.dirname(obspy.__file__)

# ObsPy's test files with responses (StationXML, dataless SEED, RESP).
_PATTERNS = (
    "core/tests/data/*.xml",
    "core/tests/data/*.seed",
    "core/tests/data/RESP*",
    "io/stationxml/tests/data/*.xml",
    "signal/tests/data/*.xml",
    "signal/tests/data/RESP*",
    "signal/tests/data/*.resp",
    "signal/tests/data/*.dataless",
    "io/xseed/tests/data/RESP*",
    "io/xseed/tests/data/*dataless*",
    "io/xseed/tests/data/*.resp",
    "io/xseed/tests/data/*.seed",
    "io/xseed/tests/data/*.xml",
)

OUTPUTS = ("VEL", "DISP", "ACC", "DEF")
T0 = UTCDateTime(2024, 1, 2, 3, 4, 5)


def obspy_data(*parts: str) -> str:
    return os.path.join(OBSPY, *parts)


def _require_data() -> None:
    """Skip without ObsPy's test data; fail instead under ``pytest
    --oracle``, which requires every oracle."""
    if not corpus_files():
        if shared.ORACLE:
            pytest.fail(
                f"--oracle: ObsPy's test data is missing from {OBSPY}: install "
                "ObsPy with its tests (pip install obspy)"
            )
        pytest.skip("ObsPy's test data is not installed")


@functools.cache
def corpus_files() -> tuple[str, ...]:
    return tuple(
        sorted({f for p in _PATTERNS for f in glob.glob(os.path.join(OBSPY, p))})
    )


@functools.cache
def corpus() -> tuple[tuple[tuple[str, str, str], Response, float], ...]:
    """``((file, channel, start), response, sampling rate)`` of every
    channel with response stages in ObsPy's test data."""
    _require_data()
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in corpus_files():
            try:
                inv = read_inventory(fn)
            except Exception:
                continue
            for net in inv:
                for sta in net:
                    for cha in sta:
                        r = cha.response
                        if r is None or not r.response_stages:
                            continue
                        key = (os.path.basename(fn), cha.code, str(cha.start_date)[:10])
                        out.append((key, r, float(cha.sample_rate or 1.0)))
    return tuple(out)


def evalresp(r: Response, freqs, **kw):
    """ObsPy's (evalresp's) spectrum, or the exception it raised."""
    kw.setdefault("hide_sensitivity_mismatch_warning", True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return r.get_evalresp_response_for_frequencies(freqs, **kw)
    except Exception as e:
        return e


def seis_inventory(responses) -> seis.Inventory:
    """The responses as seis has them, from the file ObsPy's writer makes of
    them: of the channels XX.S0..HHZ, XX.S1..HHZ, ..."""
    stations = []
    for i, r in enumerate(responses):
        one = Channel("HHZ", "", 0.0, 0.0, 0.0, 0.0, sample_rate=200.0, response=r)
        stations.append(Station(f"S{i}", 0.0, 0.0, 0.0, channels=[one]))
    inv = Inventory([Network("XX", stations=stations)], source="seis tests")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return seis.Inventory.from_obspy(inv)


def seis_response(r: Response) -> seis.inventory.Response:
    """The response of XX.S0..HHZ, see `seis_inventory()`."""
    return seis_inventory([r]).get_response("XX.S0..HHZ")


def response_columns(responses) -> dict:
    """The responses as the binding takes them."""
    doc = seis_inventory(responses)._contents.doc
    return doc.response_columns(np.arange(len(responses), dtype=np.int64))


def spectrum(r: Response, freqs, **kw) -> np.ndarray:
    """seis's spectrum of ObsPy's response, without its warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResponseWarning)
        return seis_response(r).spectrum(freqs, **kw)


def spectrum_error(ours: np.ndarray, ref: np.ndarray) -> float:
    """The largest difference at finite reference values relative to the
    largest of them (inf when the non-finite values differ in place)."""
    ok = np.isfinite(ref)
    if not np.array_equal(np.isfinite(ours), ok):
        return np.inf
    if not ok.any():
        return 0.0
    peak = np.abs(ref[ok]).max()
    err = np.abs(ours[ok] - ref[ok]).max()
    return float(err / peak) if peak else float(err)


# --------------------------------------------------------------------------
# synthetic stages
# --------------------------------------------------------------------------

FS = 100.0


def dec(rate: float = FS, correction: float = 0.0, factor: int = 1) -> dict:
    return {
        "decimation_input_sample_rate": rate,
        "decimation_factor": factor,
        "decimation_offset": 0,
        "decimation_delay": correction,
        "decimation_correction": correction,
    }


def pz(
    seq=1,
    gain=3.0,
    gf=1.0,
    nf=1.0,
    a0=2.0,
    hz=False,
    units=("M/S", "V"),
    zeros=(0j, 0j),
    **kw,
):
    kind = "LAPLACE (HERTZ)" if hz else "LAPLACE (RADIANS/SECOND)"
    return PolesZerosResponseStage(
        seq,
        gain,
        gf,
        units[0],
        units[1],
        kind,
        nf,
        list(zeros),
        [-0.2 + 0.2j, -0.2 - 0.2j, -60 + 0j],
        normalization_factor=a0,
        **kw,
    )


def digital_pz(seq=3, gain=3.0, gf=1.0, nf=1.0, a0=2.0, correction=0.0):
    return PolesZerosResponseStage(
        seq,
        gain,
        gf,
        "COUNTS",
        "COUNTS",
        "DIGITAL (Z-TRANSFORM)",
        nf,
        [0.5 + 0j],
        [0.9 + 0.05j, 0.9 - 0.05j],
        normalization_factor=a0,
        **dec(correction=correction),
    )


def coefficients(
    seq=2, gain=1.0, gf=1.0, num=(0.25, 0.5, 0.25), den=(), kind="DIGITAL", **kw
):
    if kind == "DIGITAL" and "decimation_input_sample_rate" not in kw:
        kw.update(dec())
    units = ("V", "V") if kind != "DIGITAL" else ("COUNTS", "COUNTS")
    return CoefficientsTypeResponseStage(
        seq, gain, gf, *units, kind, numerator=list(num), denominator=list(den), **kw
    )


def fir(seq=2, gain=1.0, gf=1.0, taps=(0.1, 0.2, 0.4, 0.2, 0.1), symmetry="NONE", **kw):
    if "decimation_input_sample_rate" not in kw:
        kw.update(dec())
    return FIRResponseStage(
        seq,
        gain,
        gf,
        "COUNTS",
        "COUNTS",
        symmetry=symmetry,
        coefficients=list(taps),
        **kw,
    )


def response_list(seq=1, gain=3.0, gf=1.0, units=("M/S", "V")):
    f = [0.1, 1.0, 5.0, 10.0, 20.0, 40.0]
    amp = [1.0, 2.0, 3.0, 2.0, 1.0, 0.5]
    phase = [10.0, 120.0, 170.0, -170.0, -100.0, 5.0]
    elements = [ResponseListElement(*v) for v in zip(f, amp, phase, strict=True)]
    return ResponseListResponseStage(
        seq, gain, gf, units[0], units[1], response_list_elements=elements
    )


def gain(seq=2, value=1000.0, gf=1.0, units=("V", "COUNTS")):
    return ResponseStage(seq, value, gf, units[0], units[1])


def digitizer(seq=2, value=1000.0, gf=1.0, rate=FS):
    """A digitizer as dataless SEED has it: a coefficients stage without
    coefficients from volts to counts (evalresp needs the units to chain;
    a gain-only stage does not pass them on)."""
    return CoefficientsTypeResponseStage(
        seq,
        value,
        gf,
        "V",
        "COUNTS",
        "DIGITAL",
        numerator=[],
        denominator=[],
        **dec(rate),
    )


def polynomial(seq=1, coefficients_=(0.5, 2.0), gain_=1.0):
    return PolynomialResponseStage(
        seq,
        gain_,
        1.0 if gain_ is not None else None,
        "M/S",
        "V",
        0.0,
        100.0,
        0.0,
        1.0,
        0.0,
        list(coefficients_),
    )


def response(stages, sensitivity=1.0, frequency=1.0) -> Response:
    sens = None
    if sensitivity is not None:
        sens = InstrumentSensitivity(
            sensitivity, frequency, stages[0].input_units, stages[-1].output_units
        )
    return Response(instrument_sensitivity=sens, response_stages=list(stages))


def seismometer(value: float = 1500.0, fir_taps: int = 64) -> Response:
    """A broadband velocity sensor, a digitizer gain and a long FIR filter,
    with the overall sensitivity they make. The FIR filter has no zeros on
    the unit circle: where a response is 0 to rounding, its phase is
    rounding noise, in evalresp and in seis alike."""
    taps = 0.93 ** np.arange(fir_taps)
    stages = [
        pz(1, value, 1.0, 1.0, 1.0),
        digitizer(2, 4e5, rate=200.0),
        fir(3, taps=(taps / taps.sum()).tolist(), **dec(rate=200.0, correction=0.01)),
    ]
    r = response(stages, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r.recalculate_overall_sensitivity(1.0)
    return r


def stream_of(responses, n=3000, dtype="float64", sr=200.0):
    rng = np.random.default_rng(5)
    traces = []
    for i, _ in enumerate(responses):
        data = np.cumsum(rng.standard_normal(n + 17 * i)) * 1000 + 3e4
        header = {
            "network": "XX",
            "station": f"S{i}",
            "channel": "HHZ",
            "sampling_rate": sr,
            "starttime": T0,
        }
        traces.append(obspy.Trace(data.astype(dtype), header=header))
    return obspy.Stream(traces)


def inventory_of(st, responses, start=None, end=None, extra=()):
    """An inventory with one channel per trace (plus ``extra`` channels
    ``(station, response, start, end)``)."""
    stations = []
    rows = [
        (tr.stats.station, r, start, end) for tr, r in zip(st, responses, strict=True)
    ]
    for code, r, a, b in [*rows, *extra]:
        cha = Channel(
            "HHZ", "", 0.0, 0.0, 0.0, 0.0, sample_rate=200.0, start_date=a, end_date=b
        )
        cha.response = r
        stations.append(Station(code, 0.0, 0.0, 0.0, channels=[cha]))
    return Inventory([Network("XX", stations=stations)], source="seis tests")


def stream_like(n: int):
    """``n`` traces of 1 minute at 200 Hz and an inventory with their
    responses (two calibrations of one instrument)."""
    responses = [seismometer(1500.0 + 10 * (i % 2)) for i in range(n)]
    st = stream_of(responses, n=12_000)
    return st, inventory_of(st, responses)
