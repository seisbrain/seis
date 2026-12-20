"""Instrument responses taken out of patches: each channel's is found in the
inventory by its codes, at the start of the patch. The deconvolution and the
spectra of the responses are in Rust (`seis._seis.response`); the polynomial
responses are ObsPy's few lines, here."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from itertools import chain
from numbers import Real
from typing import Any, NamedTuple

import numpy as np

from seis._patch import _convert
from seis._patch._convert import MOTION
from seis._seis import patch as _bindings
from seis._seis import response as _rs

#: The motion that each output is, where a channel records ground motion.
_OUTPUTS = {"DISP": "displacement", "VEL": "velocity", "ACC": "acceleration"}
_STAGES = ("start_stage", "end_stage", "hide_sensitivity_mismatch_warning")
#: The types the kernel reads; others become float64 first.
_READ = frozenset(np.dtype(t) for t in ("f8", "f4", "i8", "i4", "i2"))


# ------------------------------------------------------------- arguments


def _number(name: str, value) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, Real):
        raise TypeError(f"{name}: {value!r} is not a number")
    return float(value)


def _options(
    output, *, water_level, pre_filt, zero_mean, taper, taper_fraction, stages
) -> dict[str, Any]:
    """The arguments of `remove_response()` as the kernel takes them."""
    if unknown := sorted(set(stages) - set(_STAGES)):
        raise TypeError(
            f"remove_response() got an unexpected keyword argument {unknown[0]!r}"
        )
    if not isinstance(output, str) or output.upper() not in (*_OUTPUTS, "DEF"):
        raise ValueError(
            f"output: {output!r} must be one of 'DISP', 'VEL', 'ACC' or 'DEF'"
        )
    for name, value in (("zero_mean", zero_mean), ("taper", taper)):
        if not isinstance(value, bool | np.bool_):
            raise TypeError(f"{name}: {value!r} is neither True nor False")
    if water_level is not None:
        water_level = _number("water_level", water_level)
        if not math.isfinite(water_level):
            raise ValueError(f"water_level: {water_level} is neither finite nor None")
    if pre_filt is not None:
        if np.shape(pre_filt) != (4,):
            raise ValueError(f"pre_filt: {pre_filt!r} is not four frequencies")
        a, b, c, d = pre_filt = [_number("pre_filt", f) for f in pre_filt]
        if not (all(map(math.isfinite, pre_filt)) and a < b <= c < d):
            raise ValueError(
                f"pre_filt: {tuple(pre_filt)} is not f1 < f2 <= f3 < f4, all finite"
            )
    fraction = _number("taper_fraction", taper_fraction) if taper else 0.0
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"taper_fraction: {fraction} is not between 0 and 1")
    for name in _STAGES[:2]:
        stage = stages.get(name)
        if stage is not None and not _number(name, stage).is_integer():
            raise TypeError(f"{name}: {stage!r} is not a whole number")
    return {
        "output": output.upper(),
        "water_level": water_level,
        "pre_filt": pre_filt,
        "zero_mean": bool(zero_mean),
        "taper": bool(taper),
        "taper_fraction": fraction,
        **{n: None if (s := stages.get(n)) is None else int(s) for n in _STAGES[:2]},
    }


class Channel(NamedTuple):
    """A channel of a patch: its codes, start (a ``UTCDateTime``) and sampling
    interval (s)."""

    id: str
    start: Any
    delta: float


def _each(patches, read: Callable) -> list:
    """What ``read`` gives of each patch. An error of one of a `Spool` names
    it; a list has one."""
    found = []
    for k, patch in enumerate(patches):
        try:
            found.append(read(patch))
        except (OSError, TypeError, ValueError) as error:
            if isinstance(patches, list):
                raise
            raise _bindings.of_patch(k, error) from None
    return found


def _channels(patches, method: str) -> list[list[Channel]]:
    """The channels of each patch; no samples are read."""

    def read(patch) -> list[Channel]:
        if not patch.size:
            raise ValueError(f"{method}: the patch has no samples")
        codes, time = _convert.channels(patch, method)
        # (the interval of a trace of this patch, to the bit)
        times = _convert.start(time), 1.0 / float(1 / time.step_exact)
        ids = map(".".join, zip(*(codes[c] for c in _convert.CODES), strict=True))
        return [Channel(name, *times) for name in ids]

    return _each(patches, read)


# ------------------------------------------------- what patches do with them


def remove_response(patches, inventory, output, *, stages, **options) -> list:
    """Each patch (of a `Spool`, or of a list of one) without the responses of
    its channels."""
    from seis.inventory._compile import inventories

    kernel = _options(output, stages=stages, **options)
    given = inventories(inventory)
    held = _channels(patches, "remove_response")
    hide = bool(stages.get(_STAGES[2], False))
    out, motion = _deconvolved(patches, list(chain(*held)), given, kernel, hide)
    said = sorted({"output": output, **options, **stages}.items())
    call = ",".join(f"{name}='{value}'" for name, value in said)
    # (with stages left in, a result is in none of the units of an output)
    whole = kernel["end_stage"] is None
    kind = _OUTPUTS.get(kernel["output"], "") if whole else ""
    made, first = [], 0
    for patch, own in zip(patches, held, strict=True):
        mine = slice(first, first + len(own))
        # (a polynomial response leaves float32 samples in float32)
        rows = [row.astype(np.float64, copy=False) for row in out[mine]]
        named = kind if all(motion[mine]) else ""
        made.append(_made(patch, rows, named, f"remove_response({call})"))
        first = mine.stop
    return made


def remove_sensitivity(patches, inventory) -> list:
    """Each patch (of a `Spool`, or of a list of one), each channel divided by
    the overall sensitivity of its instrument."""
    from seis.inventory._compile import inventories, resolve
    from seis.inventory._diagnostics import warn

    given = inventories(inventory)
    held = _channels(patches, "remove_sensitivity")
    channels = list(chain(*held))
    responses, which, several = resolve(channels, given)
    gains = []
    for k, one in zip(which, channels, strict=True):
        value, units = _sensitivity(responses[k], one.id)
        si, kind = _motion(units)
        gains.append((value / si, kind))
    made, first = [], 0
    for patch, data in zip(patches, _each(patches, _convert.rows), strict=True):
        own = gains[first : first + len(data)]
        kinds = {kind for _, kind in own}
        kind = kinds.pop() if len(kinds) == 1 else ""
        divided = [x / gain for x, (gain, _) in zip(data, own, strict=True)]
        made.append(_made(patch, divided, kind, "remove_sensitivity()"))
        first += len(data)
    warn("several", several, 4)
    return made


def _made(patch, rows: list, kind: str, call: str):
    """The patch with these samples of its channels, which record the motion
    ``kind`` (one of `MOTION`, or ``""``)."""
    axis = patch.get_axis("time")
    data = rows[0] if patch.ndim == 1 else np.stack(rows, axis=1 - axis)
    # (the samples are others: the id that names them goes)
    attrs = {name: v for name, v in patch.attrs.items() if name != "data_id"}
    attrs["data_units"], attrs["data_type"] = MOTION.get(kind, ""), kind
    attrs["history"] = [*(attrs.get("history") or ()), call]
    return type(patch)(data, patch.coords, patch.dims, attrs)


# ------------------------------------------------------------- responses


def _deconvolved(
    patches,
    channels: list[Channel],
    inventories: list,
    options: dict,
    hide_mismatch: bool,
) -> tuple[list[np.ndarray], list[bool]]:
    """The samples of each channel of the patches without its response, and
    whether it records ground motion, in SI units. Warnings are attributed to
    the caller of the method of the patch or spool."""
    from seis.inventory._compile import compile_any, resolve
    from seis.inventory._diagnostics import warn, warn_diagnostics

    responses, which, several = resolve(channels, inventories)
    # What can fail without the samples does before any are read.
    no_gain: list[str] = []
    special = {}
    for i, one in enumerate(channels):
        if apply := _polynomial(responses[which[i]], one.id, no_gain):
            special[i] = apply
    rest = [i for i in range(len(channels)) if i not in special]
    outs: list = [None] * len(channels)
    motion = [False] * len(channels)
    data = list(chain(*_each(patches, _convert.rows)))
    for i, apply in special.items():
        outs[i] = apply(data[i])
    if rest:
        used = sorted({which[i] for i in rest})
        position = {k: j for j, k in enumerate(used)}
        names = [channels[i].id for i in rest]
        # Each response is named after the first channel that uses it.
        first: dict[int, str] = {}
        for i in rest:
            first.setdefault(which[i], channels[i].id)
        stages = options["start_stage"], options["end_stage"]
        res = _rs.remove_response_arrays(
            [
                x if (x := data[i]).dtype in _READ else x.astype(np.float64)
                for i in rest
            ],
            compile_any(
                [responses[k] for k in used], [first[k] for k in used], *stages
            ),
            np.array([position[which[i]] for i in rest], dtype=np.int64),
            np.array([channels[i].delta for i in rest], dtype=np.float64),
            names=names,
            **options,
        )
        for k, i in enumerate(rest):
            outs[i] = res["arrays"][k]
            motion[i] = bool(res["ground_motion"][k])
        warn_diagnostics(res, names, hide_mismatch, 5)
    warn("several", several, 5)
    warn("gain", no_gain, 5)
    return outs, motion


def _polynomial(response, name: str, no_gain: list[str]) -> Callable | None:
    """ObsPy's way with a polynomial response as a function of the samples;
    None for the others, which are divided out of the spectrum."""
    from obspy.core.inventory import PolynomialResponseStage

    from seis.inventory._inventory import RustResponse

    if isinstance(response, RustResponse):
        # (only responses whose first stage is not a polynomial)
        return None
    if not response.response_stages:
        if response.instrument_polynomial:
            coefficients = response.instrument_polynomial.coefficients
            return lambda data: np.poly1d(coefficients[::-1])(data)
        raise ValueError(f"{name}: the response has no stages")
    first = response.response_stages[0]
    if not isinstance(first, PolynomialResponseStage):
        return None
    if len(response.response_stages) > 1:
        gain, _ = _sensitivity(response, name)
    elif first.stage_gain is None:
        no_gain.append(name)
        gain = 1
    else:
        gain = first.stage_gain
    offset = first.coefficients[0] if len(first.coefficients) else 0
    return lambda data: data / gain + offset


def _sensitivity(response, name: str) -> tuple[float, str | None]:
    """The overall sensitivity of a response and the units it is for; of a
    polynomial first stage without one it is calculated, on a copy."""
    from obspy.core.inventory import PolynomialResponseStage

    from seis.inventory._inventory import RustResponse

    if isinstance(response, RustResponse):
        value, units = response.sensitivity()
    else:
        stages, overall = response.response_stages, response.instrument_sensitivity
        if stages and isinstance(stages[0], PolynomialResponseStage) and not overall:
            response = copy.copy(response)
            response.recalculate_overall_sensitivity()
            overall = response.instrument_sensitivity
        value, units = overall and overall.value, overall and overall.input_units
    if value is None:
        raise ValueError(f"{name}: the response has no instrument sensitivity")
    if not (math.isfinite(value) and value):
        raise ValueError(f"{name}: an instrument sensitivity of {value}")
    return float(value), units


def _motion(units: str | None) -> tuple[float, str]:
    """What takes ground motion in ``units`` to SI (1e-9 for ``"NM/S"``), and
    which of `MOTION` it is; 1 and ``""`` for other units."""
    for kind, si in MOTION.items():
        if units and (scale := _bindings.scale(units.lower(), si)):
            return scale, kind
    return 1.0, ""
