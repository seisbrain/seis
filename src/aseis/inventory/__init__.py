"""Inventories and instrument responses in Rust.

:func:`read_inventory` reads FDSN StationXML with a Rust reader into a
lazy :class:`Inventory` (an ``obspy.Inventory`` whose ObsPy objects are
built when first used; see :mod:`aseis.inventory._inventory`).

:func:`response_spectrum` evaluates responses as ObsPy's
``Response.get_evalresp_response_for_frequencies`` (evalresp) does, many
at once, each distinct stage once. ``aseis.Trace.remove_response`` and
``aseis.Stream.remove_response`` use the same code to remove responses
from data. Where aseis deliberately differs from ObsPy (analog
coefficient stages, response-list phase wrapping, non-motion input
units), ``legacy_obspy=True`` runs ObsPy's code instead.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from obspy.core.inventory import Response

from aseis._aseis import response as _rs
from aseis.inventory._compile import (
    ResponseWarning,
    compile_responses,
    warn_diagnostics,
)
from aseis.inventory._inventory import Inventory, read_inventory

__all__ = [
    "Inventory",
    "ResponseWarning",
    "fft_frequencies",
    "read_inventory",
    "response_spectrum",
]


def fft_frequencies(t_samp: float, nfft: int) -> np.ndarray:
    """The frequencies of a real FFT of ``nfft`` points at sample interval
    ``t_samp``, exactly as ObsPy's ``Response.get_evalresp_response``
    computes them (``np.linspace(0, 1 / (2 * t_samp), nfft // 2 + 1)``).
    :func:`response_spectrum` recognises this grid and evaluates long FIR
    filters on it with a chirp-z transform."""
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
    """The complex response at ``frequencies`` (Hz), as ObsPy's
    ``Response.get_evalresp_response_for_frequencies``.

    ``response`` is an ObsPy ``Response`` (the result is one-dimensional)
    or a sequence of them (one row per response). ``output`` is
    ``"DISP"``, ``"VEL"``, ``"ACC"`` or ``"DEF"`` (the response's own
    input units); ``start_stage`` and ``end_stage`` select stages by
    sequence number. Conditions ObsPy and evalresp print or warn about
    come as one :class:`ResponseWarning` per kind. ``legacy_obspy=True``
    runs ObsPy's code. The responses are not modified.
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
        compile_responses(responses, names, start_stage, end_stage),
        freqs,
        output=output,
        start_stage=start_stage,
        end_stage=end_stage,
        names=names,
    )
    warn_diagnostics(res, names, hide_sensitivity_mismatch_warning, stacklevel=2)
    spectra = res["spectra"]
    return spectra[0] if single else spectra
