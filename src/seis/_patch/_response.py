"""Instrument responses taken out of patches: each channel's is found in the
inventory by its codes, at the start of the patch, and removed in Rust
(`seis._seis.response`)."""

from __future__ import annotations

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
    """A channel of a patch: its codes, start (ns since 1970) and sampling
    interval (s)."""

    id: str
    start: int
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
    kernel = _options(output, stages=stages, **options)
    held = _channels(patches, "remove_response")
    found = _Responses(list(chain(*held)), inventory)
    hide = bool(stages.get(_STAGES[2], False))
    out, motion = _deconvolved(patches, found, kernel, hide)
    said = sorted({"output": output, **options, **stages}.items())
    call = ",".join(f"{name}='{value}'" for name, value in said)
    # (with stages left in, a result is in none of the units of an output)
    whole = kernel["end_stage"] is None
    kind = _OUTPUTS.get(kernel["output"], "") if whole else ""
    made, first = [], 0
    for patch, own in zip(patches, held, strict=True):
        mine = slice(first, first + len(own))
        named = kind if motion[mine].all() else ""
        made.append(_made(patch, out[mine], named, f"remove_response({call})"))
        first = mine.stop
    return made


def remove_sensitivity(patches, inventory) -> list:
    """Each patch (of a `Spool`, or of a list of one), each channel divided by
    the overall sensitivity of its instrument."""
    held = _channels(patches, "remove_sensitivity")
    found = _Responses(list(chain(*held)), inventory)
    gains = []
    for one, inv, row in zip(found.channels, found.which, found.rows, strict=True):
        value, units = found.inventories[inv]._contents.doc.sensitivity(row)
        if value is None:
            raise ValueError(
                f"{one.id}: the response has no instrument sensitivity; "
                "remove_response() takes its stages"
            )
        if not (math.isfinite(value) and value):
            raise ValueError(f"{one.id}: an instrument sensitivity of {value}")
        kind, si = _rs.ground_motion(units) or ("", 1.0)
        gains.append((value / si, kind))
    made, first = [], 0
    for patch, data in zip(patches, _each(patches, _convert.rows), strict=True):
        own = gains[first : first + len(data)]
        kinds = {kind for _, kind in own}
        kind = kinds.pop() if len(kinds) == 1 else ""
        divided = [x / gain for x, (gain, _) in zip(data, own, strict=True)]
        made.append(_made(patch, divided, kind, "remove_sensitivity()"))
        first += len(data)
    found.warn(4)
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


class _Responses:
    """The responses of channels: for each the place of its inventory in
    `inventories` (``which``) and its row there (``rows``). The first match is
    used, of the first inventory with one; `warn()` names those with more. An
    epoch that ends as the channel starts counts where no other contains it,
    and one whose station or network is closed where no other is open in full."""

    def __init__(self, channels: list[Channel], inventory):
        from seis.inventory._diagnostics import every
        from seis.inventory._inventory import inventories

        ids, starts = [c.id for c in channels], [c.start for c in channels]
        self.channels, self.inventories = channels, inventories(inventory, ids)
        none = np.empty(0, dtype=np.int64)
        found = [(none, none, none, none.astype(bool), none.astype(bool))]
        for k, inv in enumerate(self.inventories):
            rows, of, whole, ends = inv._responses(ids, starts)
            found.append((np.full(len(rows), k), rows, of, ~ends, whole))
        which, rows, of, *rules = map(np.concatenate, zip(*found, strict=True))
        use = np.ones(len(of), dtype=bool)
        for rule in rules:
            use &= rule | ~np.isin(of, of[use & rule])
        which, rows, of = which[use], rows[use], of[use]
        matches = np.bincount(of, minlength=len(ids))
        self._several = [ids[k] for k in np.flatnonzero(matches > 1)]
        # (each channel without one, at the start of its first record)
        missing: dict[str, np.datetime64] = {}
        for k in np.flatnonzero(matches == 0):
            missing.setdefault(ids[k], np.datetime64(starts[k], "ns"))
        if missing:
            raise ValueError(
                "no response in the inventory for "
                + every([f"{name} at {start}" for name, start in missing.items()])
                + ": leave out such channels with select() first "
                "(inventory.channels has the column has_response)"
            )
        first = np.unique(of, return_index=True)[1]
        self.which, self.rows = which[first], rows[first]

    def warn(self, stacklevel: int) -> None:
        from seis.inventory._diagnostics import warn

        warn("several", self._several, stacklevel + 1)


def _deconvolved(
    patches, found: _Responses, options: dict, hide_mismatch: bool
) -> tuple[list, np.ndarray]:
    """The samples of each channel of the patches without its response, and
    whether they are of ground motion, in SI units. Warnings are attributed to
    the caller of the method of the patch or spool."""
    from seis.inventory._diagnostics import warn_diagnostics

    # What can fail without the samples does before any are read.
    stages = {name: options[name] for name in _STAGES[:2]}
    work = []
    for k, inv in enumerate(found.inventories):
        of = np.flatnonzero(found.which == k)
        rows, position = np.unique(found.rows[of], return_inverse=True)
        columns = inv._contents.doc.response_columns(rows, **stages)
        work.append((of, columns, position.astype(np.int64)))
    data = [
        x if x.dtype in _READ else x.astype(np.float64)
        for x in chain(*_each(patches, _convert.rows))
    ]
    names = [one.id for one in found.channels]
    out: list = [None] * len(data)
    said: dict[str, np.ndarray] = {}
    for of, columns, position in work:
        res = _rs.remove_response_arrays(
            [data[i] for i in of],
            columns,
            position,
            np.array([found.channels[i].delta for i in of], dtype=np.float64),
            names=[names[i] for i in of],
            **options,
        )
        for i, samples in zip(of, res.pop("arrays"), strict=True):
            out[i] = samples
        for name, flags in res.items():
            said.setdefault(name, np.zeros(len(data), dtype=bool))[of] = flags
    if said:
        warn_diagnostics(said, names, hide_mismatch, 5)
    found.warn(5)
    return out, said.get("ground_motion", np.zeros(0, dtype=bool))
