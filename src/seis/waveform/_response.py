"""``remove_response`` and ``remove_sensitivity`` of many traces: the
lookup of each trace's response, the polynomial paths (in Python, as
ObsPy) and the calls into `seis._seis.response`."""

from __future__ import annotations

import contextlib
import copy
import math
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import obspy
from obspy.core.inventory import PolynomialResponseStage, Response

from seis._seis import response as _rs
from seis.exceptions import _Unrecognised
from seis.inventory._compile import (
    compile_any,
    resolve,
    warn,
    warn_diagnostics,
)
from seis.inventory._inventory import RustResponse
from seis.waveform import _core

_EVALRESP_KWARGS = frozenset(
    ("start_stage", "end_stage", "hide_sensitivity_mismatch_warning")
)
_OUTPUTS = ("DISP", "VEL", "ACC", "DEF")
#: The input units of sensors of ground motion, as ``seis-response`` reads
#: them (its ``Motion`` units but those of strain).
_GROUND = {
    length + per
    for length in ("M", "CM", "MM", "NM")
    for per in ("", "/S", "/SEC", "/S**2", "/(S**2)", "/SEC**2", "/(SEC**2)")
} | {"M/S/S"}


def _real(data: np.ndarray) -> bool:
    return not isinstance(data, np.ma.MaskedArray) and data.dtype.kind in "biuf"


def _stage(v: Any, name: str) -> int | None:
    """A stage number as an int (``None`` passes); ``_Unrecognised`` for a
    non-integer number, which ObsPy's code compares as it is."""
    if v is None:
        return None
    if isinstance(v, bool) or not _core._number(v):
        raise TypeError(f"{name} must be an int or None, not {type(v).__name__}")
    if not _core._int_like(v):
        raise _Unrecognised
    return int(v)


def _check(output, water_level, pre_filt, taper, taper_fraction, kwargs):
    """The validated parameters (``ValueError``/``TypeError`` before any
    trace is touched; ``_Unrecognised`` for values ObsPy's code handles)."""
    unknown = sorted(set(kwargs) - _EVALRESP_KWARGS)
    if unknown:
        raise TypeError(
            f"remove_response() got an unexpected keyword argument {unknown[0]!r}"
        )
    if not isinstance(output, str) or output.upper() not in _OUTPUTS:
        raise ValueError(
            f"requested output is {output!r} but must be one of 'DISP', 'VEL', "
            "'ACC' or 'DEF'"
        )
    if water_level is not None:
        if isinstance(water_level, bool) or not _core._number(water_level):
            raise _Unrecognised
        water_level = float(water_level)
        if not math.isfinite(water_level):
            raise ValueError(f"water_level must be finite or None, not {water_level}")
    if pre_filt is not None and len(pre_filt):
        try:
            limits = [float(f) for f in pre_filt]
        except (TypeError, ValueError):
            raise _Unrecognised from None
        if len(limits) != 4 or not (
            all(math.isfinite(f) for f in limits)
            and limits[0] < limits[1] <= limits[2] < limits[3]
        ):
            raise ValueError(
                "pre_filt must be four finite frequencies f1 < f2 <= f3 < f4, "
                f"not {tuple(pre_filt)}"
            )
        pre_filt = limits
    else:
        pre_filt = None
    if taper:
        if isinstance(taper_fraction, bool) or not _core._number(taper_fraction):
            raise _Unrecognised
        if not 0.0 <= float(taper_fraction) <= 1.0:
            raise ValueError(
                f"taper_fraction must be between 0 and 1, not {taper_fraction}"
            )
    return (
        output.upper(),
        water_level,
        pre_filt,
        float(taper_fraction) if taper else 0.0,
        _stage(kwargs.get("start_stage"), "start_stage"),
        _stage(kwargs.get("end_stage"), "end_stage"),
        bool(kwargs.get("hide_sensitivity_mismatch_warning", False)),
    )


def _sensitivity(r: Response, tr_id: str) -> Any:
    """The overall sensitivity ObsPy divides by (its own type: numpy's
    promotion of the division depends on it); for a polynomial first
    stage without one, recalculated on a copy (ObsPy stores it in the
    user's response)."""
    if isinstance(r, RustResponse):
        value = r.sensitivity()
        if value is None:
            raise ValueError(f"{tr_id}: the response has no instrument sensitivity")
        return value
    if (
        r.response_stages
        and isinstance(r.response_stages[0], PolynomialResponseStage)
        and not r.instrument_sensitivity
    ):
        r = copy.copy(r)
        r.recalculate_overall_sensitivity()
    if r.instrument_sensitivity is None or r.instrument_sensitivity.value is None:
        raise ValueError(f"{tr_id}: the response has no instrument sensitivity")
    return r.instrument_sensitivity.value


def _polynomial(r: Response, tr: obspy.Trace, no_gain: list[str]):
    """ObsPy's polynomial paths as a function of the data, or ``None``
    for the frequency-domain path."""
    if isinstance(r, RustResponse):
        # (Only responses with a first stage that is not a polynomial.)
        return None
    if not r.response_stages:
        if r.instrument_polynomial:
            coefficients = r.instrument_polynomial.coefficients
            return lambda data: np.poly1d(coefficients[::-1])(data)
        raise ValueError(f"{tr.id}: the response has no stages")
    first = r.response_stages[0]
    if not isinstance(first, PolynomialResponseStage):
        return None
    if len(r.response_stages) == 1:
        if first.stage_gain is None:
            no_gain.append(tr.id)
            gain = 1
        else:
            gain = first.stage_gain
    else:
        gain = _sensitivity(r, tr.id)
    coefficients = first.coefficients

    def apply(data):
        data = data / gain
        if len(coefficients) >= 1 and coefficients[0] != 0:
            data = data + coefficients[0]
        return data

    return apply


def _attach(tr, data, info: str):
    """A new trace of ``tr``'s with ``data``."""
    out = _core._derive(tr, data)
    out._internal_add_processing_info(info)
    return out


def check_inventory(inventory) -> None:
    """``TypeError`` for a file name given as ``inventory``: inventories
    are read first, with ``seis.read_inventory``."""
    if isinstance(inventory, str | bytes | os.PathLike):
        raise TypeError(
            f"inventory must be an Inventory, Network or a list of them, not the "
            f"path {inventory!r}: read it first with seis.read_inventory(path)"
        )


def guarded(obj, inventory, run):
    """``run()`` (ObsPy's code on the trace or stream ``obj``), restoring
    the overall sensitivities of the responses it uses: ObsPy stores a
    recalculated one in a polynomial response."""
    traces = list(obj) if isinstance(obj, obspy.Stream) else [obj]
    responses = []
    for tr in traces:  # (one at a time: ObsPy's code may fail on a later one)
        with contextlib.suppress(_Unrecognised, ValueError, TypeError):
            responses += resolve([tr], inventory)[0]
    saved = [
        (r, s, None if s is None else (s.value, s.frequency))
        for r in responses
        if not isinstance(r, RustResponse)
        for s in [r.instrument_sensitivity]
    ]
    try:
        return run()
    finally:
        for r, s, numbers in saved:
            r.instrument_sensitivity = s
            if s is not None and numbers is not None:
                s.value, s.frequency = numbers


def run(obj, name: str, done, rust: bool, inventory, args=(), kwargs=None):
    """
    ``Trace.<name>`` or ``Stream.<name>`` (``name``: ``"remove_response"``
    with its other arguments ``args`` and ``kwargs``, or
    ``"remove_sensitivity"``) of the trace or stream ``obj``: with
    ``rust`` the new traces of the Rust path as ``done(traces)``, else (or
    when it takes ObsPy's code) ObsPy's method on a copy, `guarded()`.
    """
    kwargs = kwargs or {}
    traces = obj.traces if isinstance(obj, obspy.Stream) else [obj]
    if rust:
        if name == "remove_response":
            out = remove_response(traces, inventory, *args, kwargs)
        else:
            out = remove_sensitivity(traces, inventory)
        if out is not None:
            return done(out)
    return guarded(
        obj,
        inventory,
        lambda: _core._fallback(obj, name, (inventory, *args), kwargs),
    )


def remove_response(
    traces: Sequence[obspy.Trace],
    inventory,
    output,
    water_level,
    pre_filt,
    zero_mean,
    taper,
    taper_fraction,
    plot,
    fig,
    kwargs: dict,
) -> list | None:
    """``Trace.remove_response`` of every trace (see the module docs), or
    ``None`` for ObsPy's code."""
    traces = list(traces)
    if not all(_real(tr.data) for tr in traces):
        return None
    try:
        outs, _ = deconvolved(
            traces,
            inventory,
            output,
            water_level=water_level,
            pre_filt=pre_filt,
            zero_mean=zero_mean,
            taper=taper,
            taper_fraction=taper_fraction,
            kwargs=kwargs,
            # (Attributed to the caller of the Trace or Stream method.)
            stacklevel=5,
        )
    except _Unrecognised:
        return None
    info = _core._processing_info(
        "remove_response",
        inventory,
        output,
        water_level,
        pre_filt,
        zero_mean,
        taper,
        taper_fraction,
        plot,
        fig,
        **kwargs,
    )
    return [_attach(tr, data, info) for tr, data in zip(traces, outs, strict=True)]


def deconvolved(
    traces: Sequence,
    inventory,
    output,
    *,
    water_level,
    pre_filt,
    zero_mean,
    taper,
    taper_fraction,
    kwargs: dict,
    stacklevel: int,
) -> tuple[list[np.ndarray], bool]:
    """The samples of each trace without its response, and whether every
    one records ground motion. A trace is anything with the ``id``,
    ``data``, ``stats.starttime`` and ``stats.delta`` of ObsPy's.
    Warnings are attributed ``stacklevel`` frames up (1: this one)."""
    (output_, wl, limits, fraction, start, end, hide) = _check(
        output, water_level, pre_filt, taper, taper_fraction, kwargs
    )
    responses, which, several = resolve(traces, inventory)
    # Everything that can fail is checked before any data changes.
    no_gain: list[str] = []
    special = {}
    for i, tr in enumerate(traces):
        f = _polynomial(responses[which[i]], tr, no_gain)
        if f is not None:
            special[i] = f
    rest = [i for i in range(len(traces)) if i not in special]
    outs: list = [None] * len(traces)
    motion = not special
    for i, f in special.items():
        outs[i] = f(traces[i].data)
    if rest:
        used = sorted({which[i] for i in rest})
        position = {k: j for j, k in enumerate(used)}
        names = [traces[i].id for i in rest]
        # Each response is named after the first trace that uses it.
        first: dict[int, str] = {}
        for i in rest:
            first.setdefault(which[i], traces[i].id)
        arrays = []
        for i in rest:
            data = traces[i].data
            if data.dtype not in _core._KERNEL_DTYPES:
                data = data.astype(np.float64)
            arrays.append(data)
        compiled = compile_any(
            [responses[k] for k in used], [first[k] for k in used], start, end
        )
        res = _rs.remove_response_arrays(
            arrays,
            compiled,
            np.array([position[which[i]] for i in rest], dtype=np.int64),
            np.array([float(traces[i].stats.delta) for i in rest], dtype=np.float64),
            output=output_,
            water_level=wl,
            pre_filt=limits,
            zero_mean=bool(zero_mean),
            taper=bool(taper),
            taper_fraction=fraction,
            start_stage=start,
            end_stage=end,
            names=names,
            _debug_input_addresses=_core._debug_addresses is not None,
        )
        if _core._debug_addresses is not None:
            _core._debug_addresses.extend(res["_input_addresses"])
        for k, i in enumerate(rest):
            outs[i] = res["arrays"][k]
        firsts = compiled["response_offsets"][:-1]
        units = [compiled["input_units"][int(k)] for k in firsts]
        motion = motion and all((u or "").upper() in _GROUND for u in units)
        warn_diagnostics(res, names, hide, stacklevel)
    warn("several", several, stacklevel)
    warn("gain", no_gain, stacklevel)
    return outs, motion


def remove_sensitivity(traces: Sequence[obspy.Trace], inventory) -> list | None:
    """``Trace.remove_sensitivity`` of every trace, or ``None`` for
    ObsPy's code."""
    traces = list(traces)
    if not all(_real(tr.data) for tr in traces):
        return None
    try:
        responses, which, several = resolve(traces, inventory)
    except _Unrecognised:
        return None
    values = [_sensitivity(responses[which[i]], tr.id) for i, tr in enumerate(traces)]
    arrays = []
    for tr, value in zip(traces, values, strict=True):
        # ObsPy divides: the result's dtype is numpy's promotion.
        dtype = (np.empty(0, tr.data.dtype) / value).dtype
        if dtype not in (np.float32, np.float64):
            return None
        data = tr.data
        # (The kernel reads its integer types as float64 itself.)
        kernel_int = data.dtype.kind == "i" and data.dtype in _core._KERNEL_DTYPES
        if data.dtype != dtype and not (dtype == np.float64 and kernel_int):
            data = data.astype(dtype)
        arrays.append(data)
    divisors = np.array([float(v) for v in values], dtype=np.float64)
    info = _core._processing_info("remove_sensitivity", inventory)
    res = _rs.divide_arrays(
        arrays,
        divisors,
        _debug_input_addresses=_core._debug_addresses is not None,
    )
    if _core._debug_addresses is not None:
        _core._debug_addresses.extend(res["_input_addresses"])
    outs = [
        _attach(tr, arr, info) for tr, arr in zip(traces, res["arrays"], strict=True)
    ]
    warn("several", several, 4)
    return outs
