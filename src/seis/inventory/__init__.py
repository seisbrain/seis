"""Inventories and instrument responses in Rust.

`read_inventory()` reads FDSN StationXML with a Rust reader into a
lazy `Inventory` (an ``obspy.Inventory`` whose ObsPy objects are
built when first used; see `seis.inventory._inventory`).

`response_spectrum()` evaluates responses as ObsPy's
``Response.get_evalresp_response_for_frequencies`` (evalresp) does, many
at once, each distinct stage once. ``seis.Trace.remove_response`` and
``seis.Stream.remove_response`` use the same code to remove responses
from data. Where seis deliberately differs from ObsPy (analog
coefficient stages, response-list phase wrapping, non-motion input
units), ``legacy_obspy=True`` runs ObsPy's code instead.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from obspy.core.inventory import Response

from seis._seis import response as _rs
from seis.inventory import _compile
from seis.inventory._compile import ResponseWarning
from seis.inventory._inventory import Inventory, read_inventory

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("beyreuther2010", "megies2011", "krischer2015")

__all__ = [
    "Inventory",
    "ResponseWarning",
    "evalresp_frequencies",
    "read_inventory",
    "response_spectrum",
]


def evalresp_frequencies(t_samp: float, nfft: int) -> np.ndarray:
    """
    The frequencies at which ObsPy's ``Response.get_evalresp_response``
    evaluates a response: ``nfft // 2 + 1`` points from 0 to the Nyquist
    frequency.

    They are exactly ObsPy's grid
    (``np.linspace(0, 1 / (2 * t_samp), nfft // 2 + 1)``), which ends at
    the Nyquist frequency ``1 / (2 * t_samp)`` for any ``nfft``. For an
    even ``nfft`` they are the bins of a real FFT of ``nfft`` points
    (``np.fft.rfftfreq``); for an odd ``nfft`` they are not: a real FFT
    of 5 points at 100 Hz has bins at 0, 20 and 40 Hz, this grid 0, 25 and
    50 Hz. `response_spectrum()` recognises this grid and evaluates long
    FIR filters on it with a chirp-z transform.

    Parameters
    ----------
    t_samp : float
        Sample interval (s).
    nfft : int
        Number of points of the FFT.

    Returns
    -------
    numpy.ndarray
        The ``nfft // 2 + 1`` frequencies (Hz), float64.
    """
    return np.linspace(0, 1 / (t_samp * 2.0), int(nfft // 2) + 1, dtype=np.float64)


def response_spectrum(
    response: Response | Sequence[Response],
    frequencies,
    *,
    output: str = "VEL",
    start_stage: int | None = None,
    end_stage: int | None = None,
    hide_sensitivity_mismatch_warning: bool = False,
    legacy_obspy: bool = False,
) -> np.ndarray:
    """
    The complex response at given frequencies, as ObsPy's evalresp gives it.

    It is the response ObsPy's ``Response.get_evalresp_response_for_frequencies``
    gives. The responses are not modified.

    Parameters
    ----------
    response : obspy.core.inventory.response.Response or sequence of them
        An ObsPy ``Response`` (the result is one-dimensional) or a sequence of
        them (one row per response).
    frequencies : array_like
        The frequencies (Hz), one-dimensional.
    output : str, default "VEL"
        ``"DISP"``, ``"VEL"``, ``"ACC"`` or ``"DEF"`` (the response's own
        input units).
    start_stage : int, optional
        Sequence number of the first stage used (earlier stages are left out).
    end_stage : int, optional
        Sequence number of the last stage used (later stages are left out).
    hide_sensitivity_mismatch_warning : bool, default False
        Hide the warning that the computed and reported sensitivities do not
        match.
    legacy_obspy : bool, default False
        Run ObsPy's code instead.

    Returns
    -------
    numpy.ndarray
        The complex128 response, one-dimensional for one ``Response``, else
        one row per response, as ObsPy computes it: the response's output
        units per unit of ``output`` ground motion.

    Raises
    ------
    TypeError
        If ``response`` is not a ``Response`` or a sequence of them.
    ValueError
        If ``frequencies`` is not one-dimensional or ``output`` is not a str.

    Warns
    -----
    ResponseWarning
        Conditions ObsPy and evalresp print or warn about come as one
        `ResponseWarning` per kind.
    """
    single = isinstance(response, Response)
    responses = [response] if single else list(response)
    if not all(isinstance(r, Response) for r in responses):
        raise TypeError("response must be an ObsPy Response or a sequence of them")
    freqs = np.ascontiguousarray(frequencies, dtype=np.float64)
    if freqs.ndim != 1:
        raise ValueError("frequencies must be one-dimensional")
    if legacy_obspy:
        rows = [
            r.get_evalresp_response_for_frequencies(
                freqs,
                output=output,
                start_stage=start_stage,
                end_stage=end_stage,
                hide_sensitivity_mismatch_warning=hide_sensitivity_mismatch_warning,
            )
            for r in responses
        ]
        out = np.array(rows, dtype=np.complex128).reshape(len(responses), len(freqs))
        return out[0] if single else out
    if not isinstance(output, str):
        raise ValueError(f"output must be a str, not {type(output).__name__}")
    names = [f"response {i}" for i in range(len(responses))]
    res = _rs.response_spectra(
        _compile.compile_responses(responses, names, start_stage, end_stage),
        freqs,
        output=output,
        start_stage=start_stage,
        end_stage=end_stage,
        names=names,
    )
    _compile.warn_diagnostics(
        res, names, hide_sensitivity_mismatch_warning, stacklevel=2
    )
    spectra = res["spectra"]
    return spectra[0] if single else spectra
