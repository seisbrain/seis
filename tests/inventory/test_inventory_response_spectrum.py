"""seis.inventory.response_spectrum against ObsPy's evalresp: every
bundled response, synthetic responses of every stage type and gain rule,
and the deliberate differences."""

from __future__ import annotations

import collections
import copy
import pickle
import warnings

import numpy as np
import pytest
from inventory_helpers import (
    FS,
    OUTPUTS,
    coefficients,
    corpus,
    dec,
    digital_pz,
    digitizer,
    evalresp,
    fir,
    gain,
    polynomial,
    pz,
    response,
    response_list,
    seismometer,
    spectrum_error,
)
from obspy.core.inventory.response import (
    CoefficientsTypeResponseStage,
    PolesZerosResponseStage,
    Response,
    ResponseListResponseStage,
)

from seis.inventory import evalresp_frequencies, response_spectrum
from seis.warnings import ResponseWarning

# Responses evalresp (or ObsPy's code around it) rejects and seis
# evaluates: units that do not chain from stage to stage
# (TM.SKLT..BHZ_faulty_response), FIR stages without a gain or with
# decimation on the wrong stage, and ObsPy failing on a stage without
# units (kepD5Hi47y stage 1). See crates/seis-response/PORTING.md.
LENIENT = {
    ("TM.SKLT.__.BHZ_faulty_response.xml", "BHZ"),
    ("F1_423_small.xml", "BDF"),
    ("full_random_stationxml.xml", "KO8mmGtSB2RZGby-Z"),
    ("full_random_stationxml_1_0.xml", "KO8mmGtSB2RZGby-Z"),
    ("full_random_stationxml.xml", "kepD5Hi47y"),
    ("full_random_stationxml_1_0.xml", "kepD5Hi47y"),
}

TOL = 1e-10
# Outside a response list's frequencies the spline extrapolates, and that is
# ill-conditioned: on issue3275.seed SHZ (listed 0.12-3.4 Hz, evaluated to
# 20 Hz) changing the listed values by one ulp moves the extrapolated
# spectrum by up to 3e-7 of the peak, against 4e-19 inside the band. evalresp
# built with fused multiply-adds (macOS arm64) differs there by 1.7e-8, so the
# extrapolated part is held to this bound and the listed band to TOL.
EXTRAPOLATED_TOL = 1e-6


def _analog_with_denominator(r: Response, start=None, end=None) -> bool:
    return any(
        isinstance(s, CoefficientsTypeResponseStage)
        and s.cf_transfer_function_type.startswith("ANALOG")
        and len(s.denominator)
        and (start is None or s.stage_sequence_number >= start)
        and (end is None or s.stage_sequence_number <= end)
        for s in r.response_stages
    )


# Input units of motion (crates/seis-response/src/units.rs).
_MOTION = {
    f"{scale}{unit}"
    for scale in ("", "N", "C", "M")
    for unit in (
        *("M", "M/S", "M/SEC", "M/S**2", "M/(S**2)", "M/SEC**2", "M/(SEC**2)"),
    )
} | {"M/M", "M**3/M**3", "M/S/S"}


def _listed_band(stages: list, freqs: np.ndarray) -> np.ndarray | None:
    """Where ``freqs`` lie inside every selected response list's frequencies
    (``None`` without a response list stage)."""
    lists = [s for s in stages if isinstance(s, ResponseListResponseStage)]
    if not lists:
        return None
    inside = np.ones(len(freqs), dtype=bool)
    for s in lists:
        f = [float(e.frequency) for e in s.response_list_elements]
        inside &= (freqs >= min(f)) & (freqs <= max(f))
    return inside


def _selected(r: Response, start=None, end=None) -> list:
    """The stages ObsPy evaluates for ``start_stage``/``end_stage``."""
    return [
        s
        for s in r.response_stages
        if (start is None or s.stage_sequence_number >= start)
        and (end is None or s.stage_sequence_number <= end)
    ]


def _has_bad_rate(stages) -> bool:
    rates = [s.decimation_input_sample_rate for s in stages]
    return any(v is not None and not v > 0 for v in rates)


_KIND = {
    "PolesZerosResponseStage": "PolesZeros",
    "CoefficientsTypeResponseStage": "Coefficients",
    "FIRResponseStage": "FIR",
    "ResponseListResponseStage": "ResponseList",
    "PolynomialResponseStage": "Polynomial",
    "ResponseStage": "Gain",
}


def _stage_kind(s) -> str:
    name = _KIND[type(s).__name__]
    if isinstance(s, PolesZerosResponseStage):
        return f"{name}:{s.pz_transfer_function_type}"
    if isinstance(s, CoefficientsTypeResponseStage):
        den = ":denominator" if len(s.denominator) else ""
        return f"{name}:{s.cf_transfer_function_type}{den}"
    if name == "FIR":
        return f"{name}:{s.symmetry}"
    return name


def _compare(r, freqs, outcomes, key, **kw):
    """One comparison; returns the error, or None if either side failed."""
    ref = evalresp(r, freqs, **kw)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResponseWarning)
            ours = response_spectrum(r, freqs, **kw)
    except ValueError as e:
        ours = e
    ref_failed = isinstance(ref, Exception)
    if isinstance(ours, Exception):
        if ref_failed:
            outcomes["both_error"] += 1
            return None
        text = str(ours)
        selected = _selected(r, kw.get("start_stage"), kw.get("end_stage"))
        if "cannot be converted" in text:
            assert kw["output"] in ("DISP", "ACC"), (key, kw, text)
            units = (selected[0].input_units or "").upper()
            assert units not in _MOTION, (key, kw, text)
            outcomes["d2_rejected"] += 1
        else:
            assert "decimation input sample rate" in text, (key, kw, text)
            assert _has_bad_rate(selected), (key, kw, text)
            outcomes["bad_rate"] += 1
        return None
    if ref_failed:
        outcomes["lenient"] += 1
        outcomes[key[:2]] += 1
        return None
    err = spectrum_error(ours, ref)
    if _analog_with_denominator(r, kw.get("start_stage"), kw.get("end_stage")):
        outcomes["analog_fix"] += 1
        return None
    band = _listed_band(_selected(r, kw.get("start_stage"), kw.get("end_stage")), freqs)
    if band is not None and not band.all():
        assert err < EXTRAPOLATED_TOL, (key, kw, err)
        err = spectrum_error(ours[band], ref[band])
        outcomes["extrapolated"] += 1
    assert err < TOL, (key, kw, err)
    outcomes["match"] += 1
    return err


def test_bundled_responses_match_evalresp():
    """Every bundled response, all outputs, four frequency grids and each
    stage alone match evalresp to 1e-10 of the peak, except the documented
    differences (D2 units, analog coefficients, invalid rates, lenience) and
    response-list extrapolation (``EXTRAPOLATED_TOL``)."""
    outcomes: collections.Counter = collections.Counter()
    worst: dict[str, float] = collections.defaultdict(float)
    channels = corpus()
    for key, r, fs in channels:
        grids = (
            np.linspace(0, fs / 2, 2049),
            evalresp_frequencies(1 / fs, 2000),
            evalresp_frequencies(1 / 20, 12000),
            np.logspace(-3, np.log10(fs / 2), 200),
        )
        for freqs in grids:
            for output in OUTPUTS:
                _compare(r, freqs, outcomes, key, output=output)
        for s in r.response_stages:
            q = s.stage_sequence_number
            err = _compare(
                r, grids[1], outcomes, key, output="DEF", start_stage=q, end_stage=q
            )
            if err is not None:
                worst[_stage_kind(s)] = max(worst[_stage_kind(s)], err)
    print(dict(outcomes))
    for k, v in sorted(worst.items()):
        print(f"{k:55s} {v:.1e}")
    assert len(channels) > 150
    assert outcomes["match"] > 3500
    # Each stage type is compared on its own.
    for kind in (
        "PolesZeros:LAPLACE (RADIANS/SECOND)",
        "PolesZeros:LAPLACE (HERTZ)",
        "PolesZeros:DIGITAL (Z-TRANSFORM)",
        "Coefficients:DIGITAL",
        "Coefficients:DIGITAL:denominator",
        "FIR:NONE",
        "FIR:ODD",
        "FIR:EVEN",
        "ResponseList",
        "Polynomial",
        "Gain",
    ):
        assert kind in worst, kind
    for kind in ("d2_rejected", "analog_fix", "lenient", "bad_rate", "extrapolated"):
        assert outcomes[kind] > 0, kind
    lenient = {k for k in outcomes if isinstance(k, tuple)}
    assert lenient == LENIENT


# --------------------------------------------------------------------------
# synthetic responses: every gain rule against evalresp
# --------------------------------------------------------------------------

F = np.array([0.0, 0.05, 0.5, 1.0, 3.0, 5.0, 12.5, 25.0, 49.0, 50.0])


def _cases():
    """``(name, response)`` of every combination of stage type, gain,
    gain frequency, normalization frequency, sensitivity frequency and
    decimation correction that matters to evalresp."""
    out = []
    freqs = ((1.0, 1.0, 1.0), (1.0, 1.0, 5.0), (1.0, 5.0, 5.0), (1.0, 5.0, 1.0))
    freqs += ((5.0, 1.0, 1.0), (0.5, 1.0, 1.0), (1.0, 1.0, 0.0), (0.0, 0.0, 0.0))
    for hz in (False, True):
        for nf, gf, sf in freqs:
            for sens in (True, False):
                if sens and sf == 0.0:
                    continue  # (zeros at 0 Hz: in ERROR_CASES)
                stages = [pz(1, 3.0, gf, nf, 2.5, hz=hz), gain(2)]
                if gf == 0.0:
                    stages = [
                        pz(1, 3.0, 0.0, 0.0, 2.5, hz=hz, zeros=(0j,)),
                        gain(2, gf=0.0),
                    ]
                out.append(
                    (
                        f"pz hz={hz} nf={nf} gf={gf} sf={sf} sens={sens}",
                        response(stages, 7.0 if sens else None, sf),
                    )
                )
                lowpass = [pz(1, 3.0, gf, nf, 2.5, hz=hz, zeros=()), gain(2)]
                out.append(
                    (
                        f"lowpass hz={hz} nf={nf} gf={gf} sf={sf} sens={sens}",
                        response(lowpass, 7.0 if sens else None, sf),
                    )
                )
        out.append(
            (f"pz hz={hz} alone", response([pz(1, None, None, a0=4.0)], 9.0, 2.0))
        )
    sensor = pz(1, zeros=())
    for nf, gf, sf in freqs:
        for correction in (0.0, 0.3):
            for sens in (True, False):
                st = digital_pz(3, 3.0, gf, nf, 2.0, correction)
                out.append(
                    (
                        f"digital pz nf={nf} gf={gf} sf={sf} c={correction} {sens}",
                        response([sensor, digitizer(2), st], 7.0 if sens else None, sf),
                    )
                )
                if nf != 1.0:
                    continue  # (no normalization frequency)
                st = coefficients(
                    3,
                    3.0,
                    gf,
                    (0.2, 0.3, 0.1),
                    (1.0, -0.5, 0.2),
                    **dec(correction=correction),
                )
                out.append(
                    (
                        f"iir gf={gf} sf={sf} c={correction} {sens}",
                        response([sensor, digitizer(2), st], 7.0 if sens else None, sf),
                    )
                )
    taps = {
        "sum 4": (1.0, 2.0, 0.5, 0.5),
        "sum 1.01": (0.4, 0.31, 0.2, 0.1),
        # (evalresp keeps sums in [0.98, 1.02], both ends included.)
        "sum 1.02": (0.51, 0.51),
        "sum 0.98": (0.49, 0.49),
        "sum 1.0201": (0.5, 0.5201),
        "palindrome": (0.1, 0.3, 0.3, 0.1),
        "palindrome sum 3": (1.0, 1.0, 1.0),
        "asymmetric": (0.6, 0.3, 0.1),
        "empty": (),
    }
    for name, t in taps.items():
        for gf, sf in ((1.0, 1.0), (10.0, 1.0)):
            for correction in (0.0, 0.02):
                kw = dec(correction=correction)
                for label, st in (
                    ("fir", fir(3, 2.0, gf, t, **kw)),
                    ("coefficients", coefficients(3, 2.0, gf, t, **kw)),
                ):
                    out.append(
                        (
                            f"{label} {name} gf={gf} sf={sf} c={correction}",
                            response([pz(1), digitizer(2), st], 7.0, sf),
                        )
                    )
    for sym, t in (("ODD", (0.1, 0.2, 0.4)), ("EVEN", (1.0, 2.0, 3.0))):
        for gf in (1.0, 10.0):
            st = fir(3, 2.0, gf, t, symmetry=sym, **dec(correction=0.01))
            out.append(
                (f"fir {sym} gf={gf}", response([pz(1), digitizer(2), st], 7.0, 1.0))
            )
    out.append(("fir 1000 taps", seismometer(fir_taps=1000)))
    for gf, sf in ((1.0, 1.0), (1.0, 5.0), (5.0, 1.0)):
        out.append(
            (
                f"gain gf={gf} sf={sf}",
                response([pz(1), gain(2, 3.0, gf)], 7.0, sf),
            )
        )
    out.append(
        ("polynomial c0=0", response([polynomial(1, (0.0, 2.0)), gain(2)], None))
    )
    out.append(("polynomial 1 coefficient", response([polynomial(1, (3.0,))], None)))
    out.append(
        (
            "lone polynomial without a gain",
            response([polynomial(1, (0.0, 2.0), None)], 7.0),
        )
    )
    empty = digital_pz(1, 3.0, 1.0)
    empty.poles, empty.zeros, empty.input_units = [], [], "M/S"
    out.append(("digital pz without poles or zeros", response([empty], 3.0)))
    out.append(
        (
            "pz with part of a decimation",
            response([pz(1, decimation_correction=0.0), digitizer(2), fir(3)], 7.0),
        )
    )
    # Sequence numbers, units and decimations.
    out.append(("pz stage 0", response([pz(0), digitizer(1), fir(2)], 7.0)))
    # A digital stage without a decimation: ObsPy gives it 1 sample/s.
    undecimated = digital_pz(1, 3.0, 1.0)
    for k in ("decimation_input_sample_rate", "decimation_factor", "decimation_offset"):
        setattr(undecimated, k, None)
    undecimated.decimation_delay = undecimated.decimation_correction = None
    undecimated.input_units = "M/S"
    out.append(("digital pz without a decimation", response([undecimated], None)))
    stage0 = gain(0, 5.0, units=("M/S", "M/S"))
    out.append(("gain stage 0", response([stage0, pz(1), gain(2)], 7.0)))
    for f in (1.0, 5.0):
        st = [
            gain(0, 5.0, f, units=("M/S", "M/S")),
            pz(1, zeros=()),
            digitizer(2),
            fir(3),
        ]
        out.append((f"gain stage 0 at {f} Hz, no sensitivity", response(st, None)))
        st = [pz(0, 3.0, f, zeros=()), digitizer(1), fir(2, taps=(0.6, 0.3, 0.1))]
        out.append((f"pz stage 0 gain at {f} Hz, no sensitivity", response(st, None)))
    out.append(("cm/s", response([pz(1, units=("CM/S", "V")), gain(2)], 7.0)))
    out.append(("m", response([pz(1, units=("M", "V")), gain(2)], 7.0)))
    out.append(("m/s**2", response([pz(1, units=("M/S**2", "V")), gain(2)], 7.0)))
    out.append(("nm/s", response([pz(1, units=("NM/S", "V")), gain(2)], 7.0)))
    out.append(
        (
            "decimated pz",
            response([pz(1, **dec(rate=200.0, factor=2)), digitizer(2), fir(3)], 7.0),
        )
    )
    return out


CASES = _cases()


@pytest.mark.parametrize("name, r", CASES, ids=[c[0] for c in CASES])
def test_gain_rules_match_evalresp(name, r):
    for output in ("DEF", "VEL", "DISP", "ACC"):
        ref = evalresp(r, F, output=output)
        assert not isinstance(ref, Exception), (name, output, ref)
        ours = response_spectrum(r, F, output=output)
        assert spectrum_error(ours, ref) < TOL, (name, output)
    for s in r.response_stages:
        q = s.stage_sequence_number
        kw = {"output": "DEF", "start_stage": q, "end_stage": q}
        ref = evalresp(r, F, **kw)
        if isinstance(ref, Exception):
            # evalresp cannot select a gain stage 0 alone (no stage left).
            assert q == 0, (name, q, ref)
            continue
        assert spectrum_error(response_spectrum(r, F, **kw), ref) < TOL, (name, q)


def test_gain_rule_cases_cover_every_rule():
    # (Not vacuous: the cases include every stage type.)
    kinds = {_stage_kind(s) for _, r in CASES for s in r.response_stages}
    assert len(CASES) > 150
    assert {
        "PolesZeros:LAPLACE (RADIANS/SECOND)",
        "PolesZeros:LAPLACE (HERTZ)",
        "PolesZeros:DIGITAL (Z-TRANSFORM)",
        "Coefficients:DIGITAL",
        "Coefficients:DIGITAL:denominator",
        "FIR:NONE",
        "FIR:ODD",
        "FIR:EVEN",
        "Polynomial",
        "Gain",
    } <= kinds


def _lenient_cases() -> dict:
    """``(rejected, accepted)``: responses evalresp's consistency checks
    reject, and the same responses made consistent, which evalresp
    evaluates as seis evaluates the first."""
    decimated_gain = gain(3, 2.0, units=("COUNTS", "COUNTS"))
    for k, v in dec().items():
        setattr(decimated_gain, k, v)
    pairs = {
        "a gain-only stage between": (
            [pz(1), gain(2), fir(3)],
            [pz(1), digitizer(2), fir(3)],
        ),
        "units do not chain": (
            [pz(1, units=("M/S", "FOO")), digitizer(2), fir(3)],
            [pz(1), digitizer(2), fir(3)],
        ),
        "fir without a gain": (
            [pz(1), digitizer(2), fir(3, None, None)],
            [pz(1), digitizer(2), fir(3, 1.0, 1.0)],
        ),
        "gain stage with a decimation": (
            [pz(1), digitizer(2), decimated_gain],
            [pz(1), digitizer(2), gain(3, 2.0, units=("COUNTS", "COUNTS"))],
        ),
        "a stage number missing": (
            [pz(1), digitizer(3), fir(4)],
            [pz(1), digitizer(2), fir(3)],
        ),
        "no stage 1": (
            [pz(2), digitizer(3), fir(4)],
            [pz(1), digitizer(2), fir(3)],
        ),
    }
    out = {k: (response(a, 7.0), response(b, 7.0)) for k, (a, b) in pairs.items()}
    out["a lone stage without a gain or sensitivity"] = (
        response([pz(1, None, None)], None),
        response([pz(1, 1.0, 1.0)], None),
    )
    return out


LENIENT_CASES = _lenient_cases()


@pytest.mark.parametrize("name", sorted(LENIENT_CASES))
def test_lenient_where_evalresp_rejects(name):
    """Consistency checks of evalresp that seis does not repeat."""
    rejected, accepted = LENIENT_CASES[name]
    assert isinstance(evalresp(rejected, F, output="VEL"), Exception)
    ref = evalresp(accepted, F, output="VEL")
    ours = response_spectrum(rejected, F, output="VEL")
    assert spectrum_error(ours, ref) < TOL
    np.testing.assert_array_equal(ours, response_spectrum(accepted, F, output="VEL"))


ERROR_CASES = {
    "a stage gain of 0": (response([pz(1, 0.0)], 7.0), "stage gain is 0"),
    "a digitizer gain of 0": (
        response([pz(1), digitizer(2, 0.0), fir(3)], 7.0),
        "stage gain is 0",
    ),
    "a sensitivity of 0": (response([pz(1)], 0.0), "sensitivity is 0"),
    "sensitivity where the response is 0": (
        response([pz(1), gain(2)], 7.0, 0.0),
        "cannot normalize the stage",
    ),
    "sensitivity at 0 Hz, normalized elsewhere": (
        response([pz(1, 3.0, 2.0, 2.0)], 7.0, 0.0),
        "cannot normalize the stage",
    ),
    "normalized at 0 Hz, compared at 1 Hz": (
        response([pz(1, 3.0, 0.0, 0.0), gain(2)], None),
        "cannot normalize the stage",
    ),
    "fir without a decimation": (
        response([pz(1), digitizer(2), fir(3, decimation_input_sample_rate=None)], 7.0),
        "decimation input sample rate",
    ),
}


@pytest.mark.parametrize("name", sorted(ERROR_CASES))
def test_rejected_like_evalresp(name):
    r, match = ERROR_CASES[name]
    assert isinstance(evalresp(r, F, output="VEL"), Exception)
    with pytest.raises(ValueError, match=match):
        response_spectrum(r, F, output="VEL")


# --------------------------------------------------------------------------
# deliberate differences
# --------------------------------------------------------------------------


def test_fir_taps_summing_to_zero_are_not_normalized():
    """evalresp divides by the sum of the taps (0); seis leaves them."""
    taps = (1.0, -1.0, 0.5, -0.5)
    r = response([pz(1), digitizer(2), fir(3, 2.0, 1.0, taps)], 7.0)
    w = 2 * np.pi * F / FS
    want = 2.0 * np.polyval(taps[::-1], np.exp(-1j * w))
    ours = response_spectrum(r, F, output="DEF", start_stage=3, end_stage=3)
    np.testing.assert_allclose(ours, want, rtol=1e-13, atol=1e-15)
    assert not np.isfinite(
        evalresp(r, F, output="DEF", start_stage=3, end_stage=3)
    ).all()


@pytest.mark.parametrize("den", [(40.0, 9.0, 1.0), ()])
@pytest.mark.parametrize(
    "kind, scale", [("ANALOG (RADIANS/SECOND)", 2 * np.pi), ("ANALOG (HERTZ)", 1.0)]
)
def test_analog_coefficients_are_numerator_over_denominator(kind, scale, den):
    """evalresp evaluates analog coefficients wrongly, and ObsPy refuses
    them without denominators (or without a decimation); seis evaluates
    N(s) / D(s)."""
    num = (0.0, 0.0, 1.0)
    for extra in (dec(), {}):
        st = coefficients(1, 3.0, 1.0, num, den, kind=kind, **extra)
        r = response([st], 3.0, 1.0)
        s = 1j * scale * F
        want = 3.0 * np.polyval(num[::-1], s) / np.polyval(den[::-1] or (1.0,), s)
        ours = response_spectrum(r, F, output="DEF")
        np.testing.assert_allclose(ours, want, rtol=1e-13, atol=1e-300)
        ref = evalresp(r, F, output="DEF")
        if den and extra:
            legacy = response_spectrum(r, F, output="DEF", legacy_obspy=True)
            np.testing.assert_array_equal(legacy, ref)
            assert spectrum_error(legacy, want) > 0.1
        else:
            assert isinstance(ref, Exception)


def test_response_list_phase_is_unwrapped():
    from scipy.interpolate import InterpolatedUnivariateSpline

    st = response_list(1)
    r = response([st, gain(2)], None)
    f = np.array([0.5, 2.0, 3.0, 7.0, 12.0, 15.0, 30.0])
    fl = [e.frequency for e in st.response_list_elements]
    amp = [e.amplitude for e in st.response_list_elements]
    phase = np.unwrap([e.phase for e in st.response_list_elements], period=360.0)
    wrapped = (InterpolatedUnivariateSpline(fl, phase)(f) + 180) % 360 - 180
    want = (
        3.0
        * 1000.0
        * InterpolatedUnivariateSpline(fl, amp)(f)
        * np.exp(1j * np.deg2rad(wrapped))
    )
    ours = response_spectrum(r, f, output="DEF")
    np.testing.assert_allclose(ours, want, rtol=1e-12)
    legacy = response_spectrum(r, f, output="DEF", legacy_obspy=True)
    assert spectrum_error(legacy, want) > 0.1
    np.testing.assert_allclose(np.abs(legacy), np.abs(want), rtol=1e-12)


@pytest.mark.filterwarnings("ignore:The unit 'FURLONGS' is not known to ObsPy")
@pytest.mark.parametrize("units", ["PA", "V", "FURLONGS"])
def test_non_motion_units(units):
    """VEL output of a response in other units is DEF; DISP and ACC raise
    (ObsPy treats the input as velocity, kept by legacy_obspy=True)."""
    r = response([pz(1, units=(units, "V")), gain(2)], 7.0)
    np.testing.assert_array_equal(
        response_spectrum(r, F, output="VEL"), response_spectrum(r, F, output="DEF")
    )
    for output, word in (("DISP", "displacement"), ("ACC", "acceleration")):
        with pytest.raises(ValueError, match=f"cannot be converted to {word}"):
            response_spectrum(r, F, output=output)
        legacy = response_spectrum(r, F, output=output, legacy_obspy=True)
        np.testing.assert_array_equal(legacy, evalresp(r, F, output=output))


# --------------------------------------------------------------------------
# the API
# --------------------------------------------------------------------------


def test_many_responses_at_once():
    rs = [seismometer(1500.0), seismometer(1600.0), response([pz(1), gain(2)], 7.0)]
    f = evalresp_frequencies(0.01, 3000)
    rows = response_spectrum(rs, f)
    assert rows.shape == (3, len(f)) and rows.dtype == np.complex128
    for row, r in zip(rows, rs, strict=True):
        np.testing.assert_array_equal(row, response_spectrum(r, f))
        assert spectrum_error(row, evalresp(r, f, output="VEL")) < TOL
    assert response_spectrum([], f).shape == (0, len(f))
    assert response_spectrum(rs[0], []).shape == (0,)
    legacy = response_spectrum(rs, f, legacy_obspy=True)
    assert legacy.shape == rows.shape
    assert response_spectrum(rs[0], f, legacy_obspy=True).shape == (len(f),)
    np.testing.assert_array_equal(
        evalresp_frequencies(0.01, 3001), np.linspace(0, 1 / (0.01 * 2.0), 1501)
    )


def test_evalresp_frequencies_end_at_nyquist():
    """Finding 32: ObsPy's grid, the real FFT's bins for an even ``nfft``
    only: for an odd one it still ends at the Nyquist frequency."""
    np.testing.assert_array_equal(
        evalresp_frequencies(0.01, 6), np.fft.rfftfreq(6, 0.01)
    )
    np.testing.assert_array_equal(evalresp_frequencies(0.01, 5), [0.0, 25.0, 50.0])
    assert np.fft.rfftfreq(5, 0.01).tolist() == [0.0, 20.0, 40.0]
    from seis import inventory

    assert not hasattr(inventory, "fft_frequencies")
    # finding 31: the implementation's helpers are not the namespace's
    for name in ("compile_responses", "warn_diagnostics"):
        assert not hasattr(inventory, name)


def test_responses_are_not_modified():
    rs = [seismometer(), response([polynomial(1)], None)]
    before = pickle.dumps(rs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResponseWarning)
        response_spectrum(rs, F, output="DEF")
    assert pickle.dumps(rs) == before


def test_bad_arguments():
    r = seismometer()
    with pytest.raises(TypeError, match="ObsPy Response"):
        response_spectrum([r, "x"], F)
    with pytest.raises(ValueError, match="one-dimensional"):
        response_spectrum(r, [[1.0]])
    with pytest.raises(ValueError, match="must be a str"):
        response_spectrum(r, F, output=3)
    with pytest.raises(ValueError, match="output"):
        response_spectrum(r, F, output="SPEED")
    with pytest.raises(ValueError, match=r"response 1: .*no stages"):
        response_spectrum([r, response([pz(1)], 1.0)], F, start_stage=2)
    # Non-finite frequencies give NaN, as evalresp.
    f = [1.0, np.nan, np.inf, 3.0]
    ours = response_spectrum(r, f)
    assert spectrum_error(ours, evalresp(r, f, output="VEL")) < TOL
    assert np.isnan(ours[1:3]).all()
    # (ObsPy's setters check these; the stored values can be anything.)
    for i, attribute, match in (
        (0, "_pz_transfer_function_type", "unknown transfer function"),
        (2, "_symmetry", "unknown FIR symmetry"),
    ):
        broken = copy.deepcopy(r)
        setattr(broken.response_stages[i], attribute, "NONSENSE")
        with pytest.raises(ValueError, match=f"response 0: {match}"):
            response_spectrum(broken, F)
    broken = response([coefficients(1)], 1.0)
    broken.response_stages[0]._cf_transfer_function_type = "NONSENSE"
    with pytest.raises(ValueError, match="response 0: unknown transfer function"):
        response_spectrum(broken, F)


MISMATCH_CASES = {
    # (response, stage selection, whether evalresp warns)
    "gain 2, A0 10, sensitivity 2": (
        response([pz(1, 2.0, 1.0, 1.0, 10.0)], 2.0),
        {},
        False,
    ),
    "gain 2, A0 10, sensitivity 20": (
        response([pz(1, 2.0, 1.0, 1.0, 10.0)], 20.0),
        {},
        True,
    ),
    "gains 2 x 100, sensitivity 208": (
        response([pz(1, 2.0), digitizer(2, 100.0)], 208.0),
        {},
        False,
    ),
    "gains 2 x 100, sensitivity 212": (
        response([pz(1, 2.0), digitizer(2, 100.0)], 212.0),
        {},
        True,
    ),
    "stage 2 of 2 x 100, sensitivity 200": (
        response([pz(1, 2.0), digitizer(2, 100.0)], 200.0),
        {"start_stage": 2},
        True,
    ),
    "lone polynomial g / c1 = 0.5, sensitivity 7": (
        response([polynomial(1, (0.0, 2.0), None)], 7.0),
        {},
        True,
    ),
    "polynomial g / c1 = 3.5, sensitivity 3.5": (
        response([polynomial(1, (0.0, 2.0), 7.0)], 3.5),
        {},
        False,
    ),
}


@pytest.mark.parametrize("name", sorted(MISMATCH_CASES))
def test_sensitivity_mismatch_warning_like_evalresp(name, capfd):
    """evalresp compares the product of the stage gains with the
    sensitivity (printing its warning to stderr)."""
    r, kw, expected = MISMATCH_CASES[name]
    capfd.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r.get_evalresp_response_for_frequencies(
            F, output="DEF", hide_sensitivity_mismatch_warning=False, **kw
        )
    assert ("sensitivities differ" in capfd.readouterr().err) == expected
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        response_spectrum(r, F, output="DEF", **kw)
    ours = any("sensitivities differ" in str(x.message) for x in w)
    assert ours == expected


def test_singular_digital_filters():
    """A pole on the unit circle at 0 Hz: evalresp returns NaN there,
    seis 0 (as for any division by 0). A digital IIR stage whose response
    is 0 at the sensitivity frequency: evalresp returns NaN everywhere,
    seis raises (as evalresp does for poles and zeros)."""
    f = np.array([0.0, 1.0, 5.0])
    stages = [
        coefficients(3, 1.0, 1.0, (1.0,), (1.0, -1.0)),
        digital_pz(3, 1.0, 1.0),
    ]
    stages[1].poles = [1.0 + 0j]
    for st in stages:
        r = response([pz(1), digitizer(2), st], 7.0)
        kw = {"output": "DEF", "start_stage": 3, "end_stage": 3}
        ref = evalresp(r, f, **kw)
        ours = response_spectrum(r, f, **kw)
        assert np.isnan(ref[0]) and ours[0] == 0
        assert np.abs(ours[1:] - ref[1:]).max() < TOL * np.abs(ref[1:]).max()
    st = coefficients(1, 1.0, 1.0, (1.0, -1.0), (1.0, 0.5))
    st.input_units = "M/S"
    r = response([st], 7.0, 0.0)
    assert np.isnan(evalresp(r, f, output="DEF")).all()
    with pytest.raises(ValueError, match="cannot normalize"):
        response_spectrum(r, f, output="DEF")


def test_response_list_at_0_hz_only():
    """ObsPy fails without a positive frequency (it looks for the lowest
    one to check extrapolation); seis evaluates the spline at 0 Hz, as
    it does on any grid that includes 0 Hz."""
    r = response([response_list(1)], 3.0)
    f = np.array([0.0])
    assert isinstance(evalresp(r, f, output="DEF"), Exception)
    out = response_spectrum(r, f, output="DEF")
    with_more = response_spectrum(r, np.array([0.0, 1.0]), output="DEF")
    assert out[0] == with_more[0] and np.isfinite(out).all()


def test_warnings_are_aggregated():
    mismatched = response([pz(1), gain(2)], 1.0)
    match = r"sensitivities differ.*response 0, response 1"
    with pytest.warns(ResponseWarning, match=match) as w:
        response_spectrum([mismatched, mismatched], F)
    assert w[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        response_spectrum(mismatched, F, hide_sensitivity_mismatch_warning=True)
    with pytest.warns(ResponseWarning, match="DC offset"):
        response_spectrum(response([polynomial(1)], None), F, output="DEF")
    many = [response([response_list(1), gain(2)], None)] * 12
    with pytest.warns(ResponseWarning, match=r"extrapolated.*response 9 and 2 more"):
        response_spectrum(many, [0.01, 1.0], output="DEF")
