"""Instrument responses taken out of patches: each channel's is found in the
inventory by its codes, at the start of the patch. The deconvolution and the
spectra of the responses are in Rust (`seis._seis.response`); the polynomial
responses are ObsPy's few lines, here."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from functools import partial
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
    """A channel of a patch: its codes, start (a ``UTCDateTime``), sampling
    interval (s) and number of samples."""

    id: str
    start: Any
    delta: float
    count: int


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
        # (the interval of the rate that the file states, so files of one clock
        # that drifts share the spectra of their responses)
        times = _convert.start(time), 1.0 / patch._raw.rate, len(time)
        ids = map(".".join, zip(*(codes[c] for c in _convert.CODES), strict=True))
        return [Channel(name, *times) for name in ids]

    return _each(patches, read)


# ------------------------------------------------- what patches do with them


def remove_response(patches, inventory, output, *, stages, **options) -> list:
    """Each patch (of a `Spool`, or of a list of one) without the responses of
    its channels. They are found now; the samples may wait, as those of every
    step."""
    from seis.inventory._compile import inventories

    kernel = _options(output, stages=stages, **options)
    given = inventories(inventory)
    held = _channels(patches, "remove_response")
    hide = bool(stages.get(_STAGES[2], False))
    removal = _Removal(list(chain(*held)), given, kernel, hide)
    said = sorted({"output": output, **options, **stages}.items())
    call = ",".join(f"{name}='{value}'" for name, value in said)
    # (with stages left in, a result is in none of the units of an output)
    whole = kernel["end_stage"] is None
    kind = _OUTPUTS.get(kernel["output"], "") if whole else ""
    made, first = [], 0
    for patch, own in zip(patches, held, strict=True):
        moves = all(removal.motion[first : first + len(own)])
        run = partial(removal, first)
        named = kind if moves else ""
        made.append(_made(patch, run, named, "remove_response", f"({call})"))
        first += len(own)
    return made


def remove_sensitivity(patches, inventory) -> list:
    """Each patch (of a `Spool`, or of a list of one), each channel divided by
    the overall sensitivity of its instrument. The samples may wait, as with
    `remove_response()`."""
    from seis.inventory._compile import inventories, resolve
    from seis.inventory._diagnostics import warn

    given = inventories(inventory)
    held = _channels(patches, "remove_sensitivity")
    channels = list(chain(*held))
    responses, which, several = resolve(channels, given)
    gains = []
    for k, one in zip(which, channels, strict=True):
        value, units = _sensitivity(responses[k], one.id)
        kind, si = _rs.ground_motion(units) or ("", 1.0)
        gains.append((value / si, kind))
    made, first = [], 0
    for patch, own in zip(patches, held, strict=True):
        mine = gains[first : first + len(own)]
        kinds = {kind for _, kind in mine}
        kind = kinds.pop() if len(kinds) == 1 else ""
        run = partial(_divided, [gain for gain, _ in mine])
        dtype = "float32" if patch.dtype == np.float32 else "float64"
        made.append(_made(patch, run, kind, "remove_sensitivity", "()", dtype))
        first += len(own)
    warn("several", several, 4)
    return made


def _divided(gains: list[float], rows: np.ndarray) -> list[np.ndarray]:
    return [row / gain for row, gain in zip(rows, gains, strict=True)]


def _made(patch, change, kind: str, step: str, call: str, dtype: str = "float64"):
    """The patch of what ``change`` makes of the rows of its channels, which
    record the motion ``kind`` (one of `MOTION`, or ``""``)."""
    # (the samples are others: the id that names them goes)
    attrs = {name: v for name, v in patch.attrs.items() if name != "data_id"}
    attrs["data_units"], attrs["data_type"] = MOTION.get(kind, ""), kind
    attrs["history"] = [*(attrs.get("history") or ()), step + call]
    axis = patch.get_axis("time")

    def run(data: np.ndarray) -> np.ndarray:
        rows = change(np.atleast_2d(data if axis == data.ndim - 1 else data.T))
        out = rows[0] if data.ndim == 1 else np.stack(rows, axis=1 - axis)
        # (a polynomial response leaves float32 samples in float32)
        return out.astype(dtype, copy=False)

    return type(patch)._of(patch._raw.computed(step, attrs, dtype, run))


# ------------------------------------------------------------- responses


class _Removal:
    """
    The removal of the responses of channels whose samples come later, those
    of a patch at a time and as often as needed.

    Attributes
    ----------
    motion : list of bool
        Whether each channel records ground motion, in SI units.
    """

    def __init__(
        self,
        channels: list[Channel],
        inventories: list,
        options: dict,
        hide_mismatch: bool,
    ):
        """Finds the responses and compiles them. Warnings are attributed to
        the caller of the method of the patch or spool."""
        from seis.inventory._compile import compile_any, resolve
        from seis.inventory._diagnostics import warn, warn_diagnostics

        responses, which, several = resolve(channels, inventories)
        no_gain: list[str] = []
        self._polynomials = {}
        for i, one in enumerate(channels):
            if apply := _polynomial(responses[which[i]], one.id, no_gain):
                self._polynomials[i] = apply
        rest = [i for i in range(len(channels)) if i not in self._polynomials]
        self._place = {i: k for k, i in enumerate(rest)}
        self.motion = [False] * len(channels)
        if rest:
            used = sorted({which[i] for i in rest})
            names = [channels[i].id for i in rest]
            # Each response is named after the first channel that uses it.
            first: dict[int, str] = {}
            for i in rest:
                first.setdefault(which[i], channels[i].id)
            stages = options["start_stage"], options["end_stage"]
            self._removal = _rs.Removal(
                [channels[i].count for i in rest],
                compile_any(
                    [responses[k] for k in used], [first[k] for k in used], *stages
                ),
                np.searchsorted(used, [which[i] for i in rest]).astype(np.int64),
                np.array([channels[i].delta for i in rest], dtype=np.float64),
                names=names,
                **options,
            )
            report = self._removal.report
            for i, moves in zip(rest, report["ground_motion"], strict=True):
                self.motion[i] = bool(moves)
            warn_diagnostics(report, names, hide_mismatch, 5)
        warn("several", several, 5)
        warn("gain", no_gain, 5)

    def __call__(self, first: int, rows: np.ndarray) -> list[np.ndarray]:
        """The samples of the channels from place ``first`` on without their
        responses."""
        outs: list = [None] * len(rows)
        rest = []
        for k, row in enumerate(rows):
            if apply := self._polynomials.get(first + k):
                outs[k] = apply(row)
            else:
                rest.append(k)
        if rest:
            given = rows if rows.dtype in _READ else rows.astype(np.float64)
            made = self._removal.process(
                self._place[first + rest[0]], [given[k] for k in rest]
            )
            for k, out in zip(rest, made, strict=True):
                outs[k] = out
        return outs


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
            return np.poly1d(coefficients[::-1])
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
