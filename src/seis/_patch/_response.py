"""Instrument responses taken out of patches: each channel's is found in the
inventory by its codes, at the start of the patch, and removed in Rust
(`seis._seis.response`)."""

from __future__ import annotations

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
    """A channel of a patch: its codes, start (ns since 1970), sampling
    interval (s) and number of samples."""

    id: str
    start: int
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
    kernel = _options(output, stages=stages, **options)
    held = _channels(patches, "remove_response")
    found = _Responses(list(chain(*held)), inventory)
    hide = bool(stages.get(_STAGES[2], False))
    removal = _removal(found, kernel, hide)
    motion = removal.report["ground_motion"]
    said = sorted({"output": output, **options, **stages}.items())
    call = ",".join(f"{name}='{value}'" for name, value in said)
    # (with stages left in, a result is in none of the units of an output)
    whole = kernel["end_stage"] is None
    kind = _OUTPUTS.get(kernel["output"], "") if whole else ""
    made, first = [], 0
    for patch, own in zip(patches, held, strict=True):
        named = kind if motion[first : first + len(own)].all() else ""
        run = partial(_removed, removal, first)
        one = _made(patch, run, named, "remove_response", f"({call})")
        if kernel["pre_filt"] is not None:  # the band that is left, for `spectra()`
            one = one.update_attrs(pre_filt=tuple(map(float, kernel["pre_filt"])))
        made.append(one)
        first += len(own)
    return made


def remove_sensitivity(patches, inventory) -> list:
    """Each patch (of a `Spool`, or of a list of one), each channel divided by
    the overall sensitivity of its instrument. The samples may wait, as with
    `remove_response()`."""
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
    for patch, own in zip(patches, held, strict=True):
        mine = gains[first : first + len(own)]
        kinds = {kind for _, kind in mine}
        kind = kinds.pop() if len(kinds) == 1 else ""
        run = partial(_divided, [gain for gain, _ in mine])
        dtype = "float32" if patch.dtype == np.float32 else "float64"
        made.append(_made(patch, run, kind, "remove_sensitivity", "()", dtype))
        first += len(own)
    found.warn(4, lambda a, i, b, j: a.sensitivity(i) != b.sensitivity(j))
    return made


def _removed(removal: _rs.Removal, first: int, rows: np.ndarray) -> list[np.ndarray]:
    """The samples of the channels from place ``first`` on."""
    given = rows if rows.dtype in _READ else rows.astype(np.float64)
    return removal.process(first, list(given))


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
        return out.astype(dtype, copy=False)

    return type(patch)._of(patch._raw.computed(step, attrs, dtype, run))


# ------------------------------------------------------------- responses


class _Responses:
    """The responses of channels: for each the place of its inventory in
    `inventories` (``which``) and its row there (``rows``). The first match is
    used, of the first inventory with one; `warn()` names those with more, and
    those with another before their last sample. Whatever the order of the
    inventories, an epoch that ends as the record starts counts where no other
    contains the start, then one whose station or network is closed where no
    other is open in full, then one whose station or network ends as the record
    starts where that of no other goes on."""

    def __init__(self, channels: list[Channel], inventory):
        from seis.inventory._diagnostics import every
        from seis.inventory._inventory import inventories

        ids, starts = [c.id for c in channels], [c.start for c in channels]
        self.channels, self.inventories = channels, inventories(inventory, ids)
        none = np.empty(0, dtype=np.int64)
        found = [(none, none, none, *[none.astype(bool)] * 3)]
        for k, inv in enumerate(self.inventories):
            rows, of, whole, ends, above = inv._responses(ids, starts)
            found.append((np.full(len(rows), k), rows, of, ~ends, whole, ~above))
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

    def warn(self, stacklevel: int, differ: Callable) -> None:
        """``differ(document, row, document, row)`` says whether two responses
        do."""
        from seis.inventory._diagnostics import warn

        warn("several", self._several, stacklevel + 1)
        warn("changed", self._changes(differ), stacklevel + 1)

    def _changes(self, differ: Callable) -> list[str]:
        """The channels with a response that differs from the one used and begins
        before their last sample, and when the first does."""
        ids, starts = [c.id for c in self.channels], [c.start for c in self.channels]
        ends = [c.start + round((c.count - 1) * c.delta * 1e9) for c in self.channels]
        docs = [inv._contents.doc for inv in self.inventories]
        first: dict[int, int] = {}
        for doc, inv in zip(docs, self.inventories, strict=True):
            for row, k, at in zip(*inv._begun(ids, starts, ends), strict=True):
                used = docs[self.which[k]], self.rows[k]
                if at < first.get(k, at + 1) and differ(*used, doc, row):
                    first[k] = at
        when = np.array([first[k] for k in sorted(first)], dtype="datetime64[us]")
        texts = np.datetime_as_string(when, unit="auto")
        return [f"{ids[k]} at {at}" for k, at in zip(sorted(first), texts, strict=True)]


def _removal(found: _Responses, options: dict, hide_mismatch: bool) -> _rs.Removal:
    """The removal of these responses from samples that come later, those of a
    patch at a time and as often as needed. Warnings are attributed to the
    caller of the method of the patch or spool."""
    from seis.inventory._diagnostics import warn_diagnostics

    stages = {name: options[name] for name in _STAGES[:2]}
    # (one removal for all inventories: it bounds the spectra that it holds)
    columns, before = [], 0
    place = np.empty(len(found.channels), dtype=np.int64)
    for k, inv in enumerate(found.inventories):
        of = found.which == k
        rows, position = np.unique(found.rows[of], return_inverse=True)
        columns.append(inv._contents.doc.response_columns(rows, **stages))
        place[of] = before + position
        before += len(rows)
    names = [one.id for one in found.channels]
    removal = _rs.Removal(
        [one.count for one in found.channels],
        columns,
        place,
        np.array([one.delta for one in found.channels], dtype=np.float64),
        names=names,
        **options,
    )
    warn_diagnostics(removal.report, names, hide_mismatch, 5)
    found.warn(5, lambda a, i, b, j: not a.same_response(i, b, j))
    return removal
