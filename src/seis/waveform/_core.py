"""Rust-backed ``Trace`` and ``Stream``: the gathering of trace arrays, the
calls into `seis._seis.waveform` and the building of results."""

from __future__ import annotations

import copy
import inspect
import math
import sys
import warnings
from collections.abc import MutableMapping, Sequence
from typing import Any

import numpy as np
import obspy
from obspy import UTCDateTime
from obspy.core import compatibility
from obspy.core.trace import Stats, _data_sanity_checks
from obspy.core.util import AttribDict
from obspy.core.util.base import create_empty_data_chunk

from seis._seis import waveform as _rs
from seis.citations import cite
from seis.citations._bib import OBSPY

__all__ = ["Stream", "Trace", "from_obspy", "read", "to_obspy"]

# dtypes the kernels read without a copy (native byte order).
_KERNEL_DTYPES = frozenset(np.dtype(t) for t in ("f8", "f4", "i8", "i4", "i2"))
_WORDS = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
_ATOMIC = frozenset((str, int, float, bool, type(None)))
_LEAVES = _ATOMIC | {UTCDateTime}
_BUTTERWORTH = ("bandpass", "bandstop", "lowpass", "highpass")
_WINDOW_PARAMS = {
    "barthann": (),
    "bartlett": (),
    "blackman": (),
    "blackmanharris": (),
    "bohman": (),
    "boxcar": (),
    "flattop": (),
    "hamming": (),
    "hann": (),
    "nuttall": (),
    "parzen": (),
    "triang": (),
    "gaussian": ("std",),
    "general_gaussian": ("p", "sig"),
    "kaiser": ("beta",),
}
_MASKED_MSG = (
    "Trace with masked values found. This is not supported for this "
    "operation. Try the split() method on Trace/Stream to produce a Stream "
    "with unmasked Traces."
)

#: When a list, every kernel call appends the data addresses Rust read or
#: wrote (tests use it to prove that inputs are not copied).
_debug_addresses: list[int] | None = None


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _processing_info(name: str, *args: Any, **kwargs: Any) -> str:
    """The ``stats.processing`` entry ObsPy's ``_add_processing_info``
    writes for ``Trace.<name>(*args, **kwargs)``."""
    func = getattr(obspy.Trace, name)
    bound = inspect.signature(func).bind(None, *args, **kwargs)
    bound.apply_defaults()
    callargs = dict(bound.arguments)
    callargs.pop("self")
    kwargs_ = callargs.pop("kwargs", {})

    def fmt(k: str, v: Any) -> str:
        return f"{k}='{v}'" if isinstance(v, str) else f"{k}={v!r}"

    arguments = [fmt(k, v) for k, v in callargs.items()]
    arguments += [fmt(k, v) for k, v in kwargs_.items()]
    arguments.sort()
    return f"ObsPy {obspy.__version__}: {func.__name__}({'::'.join(arguments)})"


def _split(data: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """The plain data, the mask (``None`` when nothing is masked) and
    whether the data is a masked array."""
    if isinstance(data, np.ma.MaskedArray):
        mask = np.ma.getmask(data)
        if mask is np.ma.nomask or not mask.any():
            return np.ma.getdata(data), None, True
        return np.ma.getdata(data), np.ascontiguousarray(mask, dtype=bool), True
    return data, None, False


_NEW_DATA = (
    "seis traces are immutable: {} would change the trace; for new data "
    "make a new trace, seis.Trace(data=x, header=tr.stats)"
)


def _trace_class(tr: obspy.Trace) -> type[Trace]:
    return type(tr) if isinstance(tr, Trace) else Trace


def _read_only(data: np.ndarray) -> np.ndarray:
    """A read-only view of ``data`` (of its data and mask for a masked
    array); ``data`` itself, and its flags, are not changed."""
    if isinstance(data, np.ma.MaskedArray):
        # A read-only mask, all False for np.ma.nomask (numpy would make a
        # writable one for the first masked sample); the fill value and
        # hard mask kept, the caller's fill value not set.
        out = np.ma.MaskedArray(
            _read_only(np.ma.getdata(data)),
            mask=_read_only(np.ma.getmaskarray(data)),
            fill_value=vars(data).get("_fill_value"),
            hard_mask=data.hardmask,
        )
        return out
    view = data.view()
    view.flags.writeable = False
    return view


def _thaw(tr: obspy.Trace) -> None:
    """Give ``tr`` a writable copy of its data (for ObsPy's code, which
    changes data in place)."""
    object.__setattr__(tr, "data", tr.data.copy())


def _stored(tr: obspy.Trace, data: np.ndarray) -> np.ndarray:
    """``data`` as a trace stores it: ObsPy's checks, then a read-only view
    of the (contiguous) data."""
    _data_sanity_checks(data)
    if tr._always_contiguous:
        data = np.require(data, requirements=["C_CONTIGUOUS"])
    return _read_only(data)


def _derive(tr: obspy.Trace, data: np.ndarray, /, **changes) -> Trace:
    """A new seis trace of ``tr``'s with ``data`` (not copied; stored
    read-only), ``npts`` its length, and the stats ``changes``."""
    data = _stored(tr, data)
    return _new_trace(tr, data, _replaced(tr.stats, {"npts": len(data), **changes}))


def _new_trace(tr: obspy.Trace, data: np.ndarray, stats: Stats) -> Trace:
    """A new seis trace with ``data`` and ``stats`` (both stored as they
    are) and copies of ``tr``'s other attributes."""
    cls = _trace_class(tr)
    new = cls.__new__(cls)
    object.__setattr__(new, "stats", stats)
    for k, v in tr.__dict__.items():
        if k not in ("stats", "data"):
            object.__setattr__(new, k, copy.deepcopy(v))
    object.__setattr__(new, "data", data)
    return new


def _replaced(stats: Stats, changes: dict) -> Stats:
    """Frozen copy of ``stats`` with ``changes``, set as ObsPy's ``Stats``
    sets fields (derived fields updated, types checked)."""
    new = _copy_stats(stats)
    for k, v in changes.items():
        Stats.__setitem__(new, k, v)
    # (A copy of frozen stats is frozen; new values that hold nothing that
    # can change leave it so.)
    if type(new) is _FrozenStats and all(type(v) in _LEAVES for v in changes.values()):
        return new
    return _freeze_stats(new)


def _copy_stats(stats: Stats) -> Stats:
    """``copy.deepcopy(stats)``, four times faster for the usual stats:
    strings and numbers are shared (they cannot change in place), times
    and lists of strings copied directly, anything else deep-copied. One
    memo keeps values shared between fields (or referring back to the
    stats) shared in the copy, as ``deepcopy`` does. Frozen stats give
    frozen copies."""
    new = object.__new__(type(stats))
    memo: dict[int, Any] = {id(stats): new}
    d = new.__dict__
    for k, v in stats.__dict__.items():
        t = type(v)
        if t in _ATOMIC:
            d[k] = v
            continue
        if id(v) in memo:
            d[k] = memo[id(v)]
            continue
        if t is UTCDateTime:
            c = UTCDateTime(ns=v.ns, precision=v.precision)
        elif (t is list or t is _FrozenList) and all(type(x) in _ATOMIC for x in v):
            c = t(v)
        else:
            c = copy.deepcopy(v, memo)
        memo[id(v)] = d[k] = c
    return new


# --------------------------------------------------------------------------
# frozen stats
# --------------------------------------------------------------------------


def _refuse(name: str, args: tuple, keyed: bool) -> None:
    """``TypeError`` for a change to frozen stats (``name`` the method,
    ``args`` its arguments, ``keyed`` for the stats themselves, whose keys
    are ``replace_stats`` keywords), unless ObsPy's own code makes it (two
    frames up). Callers in `collections.abc` are the mixin methods
    (``setdefault``, ``pop``, ...), which the frozen classes let through
    only for ObsPy's code."""
    caller = sys._getframe(2).f_globals.get("__name__", "")
    if caller in ("obspy", _MIXINS) or caller.startswith("obspy."):
        return
    if name in ("__setitem__", "__setattr__") and isinstance(args[0], str):
        what, hint = f"setting {args[0]!r}", f"{args[0]}=..." if keyed else "..."
    elif name in ("__delitem__", "__delattr__"):
        what, hint = f"deleting {args[0]!r}", "..."
    else:
        what, hint = f"{name}()", "..."
    raise TypeError(
        f"seis trace stats are immutable: {what} would change them; use "
        f"tr.replace_stats({hint}) or st.replace_stats({hint}) for new traces "
        "with changed stats"
    )


def _gated(base: type, name: str):
    """``base``'s method ``name``, refused outside ObsPy's code; after
    ObsPy's code, new dicts and lists in the object are frozen too."""
    func = getattr(base, name)
    keyed = base is Stats

    def method(self, *args, **kwargs):
        _refuse(name, args, keyed)
        out = func(self, *args, **kwargs)
        _refreeze(self)
        return out

    method.__name__ = method.__qualname__ = name
    return method


# The module of MutableMapping's mixin methods ("collections.abc").
_MIXINS = MutableMapping.setdefault.__globals__["__name__"]
_ATTRIB_EDITS = (
    "__setitem__",
    "__setattr__",
    "__delitem__",
    "__delattr__",
    "update",
    "setdefault",
    "pop",
    "popitem",
    "clear",
)
_DICT_EDITS = (
    "__setitem__",
    "__delitem__",
    "__ior__",
    "update",
    "setdefault",
    "pop",
    "popitem",
    "clear",
)
_LIST_EDITS = (
    "__setitem__",
    "__delitem__",
    "__iadd__",
    "__imul__",
    "append",
    "extend",
    "insert",
    "pop",
    "remove",
    "clear",
    "sort",
    "reverse",
)


class _FrozenStats(Stats):
    """The stats of a seis trace: ObsPy's `Stats`, every change refused
    (``TypeError``) outside ObsPy's own code. The dicts and lists in it
    are frozen too (`_FrozenAttribDict`, `_FrozenDict`, `_FrozenList`)."""


class _FrozenAttribDict(AttribDict):
    """An `AttribDict` in frozen stats (``stats.mseed``, ``stats.sac``)."""


class _FrozenDict(dict):
    """A dict in frozen stats (inside a list or tuple)."""

    __slots__ = ()

    def __reduce__(self):
        # Pickle and copy without the refused methods, the dict itself
        # first (so that it may hold itself).
        return _FrozenDict, (), dict(self)

    def __setstate__(self, state):
        dict.update(self, state)


class _FrozenList(list):
    """A list in frozen stats (``stats.processing``)."""

    __slots__ = ()

    def __reduce__(self):
        return _FrozenList, (), list(self)

    def __setstate__(self, state):
        list.extend(self, state)


for _cls, _base, _names in (
    (_FrozenStats, Stats, _ATTRIB_EDITS),
    (_FrozenAttribDict, AttribDict, _ATTRIB_EDITS),
    (_FrozenDict, dict, _DICT_EDITS),
    (_FrozenList, list, _LIST_EDITS),
):
    for _name in _names:
        setattr(_cls, _name, _gated(_base, _name))

# The frozen class of each plain container, and back.
_FROZEN = {
    Stats: _FrozenStats,
    AttribDict: _FrozenAttribDict,
    dict: _FrozenDict,
    list: _FrozenList,
}
_THAWED = {v: k for k, v in _FROZEN.items()}
_PLAIN = frozenset((*_FROZEN, tuple))
_CONTAINERS = _PLAIN | frozenset(_THAWED)


def _freeze_stats(stats: Stats) -> Stats:
    """``stats``, a new object seis owns, frozen: its class, and frozen
    copies of the containers in it (the input's are left as they are, as
    they may be the caller's)."""
    return _convert_stats(stats, frozen=True)


def _thaw_stats(stats: Stats) -> Stats:
    """``stats``, a new object seis owns, made plain ObsPy `Stats` with
    plain copies of the containers in it."""
    return _convert_stats(stats, frozen=False)


def _convert_stats(stats: Stats, frozen: bool, root: Any = None) -> Stats:
    """``stats`` frozen or plain, in place (``root``, the stats it was
    copied from, stands for it in its values)."""
    object.__setattr__(stats, "__class__", _FrozenStats if frozen else Stats)
    memo: dict[int, Any] = {id(stats): stats, id(root): stats}
    _convert_values(stats.__dict__, frozen, memo)
    return stats


def _refreeze(obj: Any) -> None:
    """Freeze the plain containers ObsPy's code put into the frozen
    ``obj`` (``tr.stats.paz = AttribDict()`` and its fields)."""
    memo = {id(obj): obj}
    if isinstance(obj, list):
        for i, x in enumerate(obj):
            if type(x) in _PLAIN:
                list.__setitem__(obj, i, _convert(x, True, memo))
    else:
        _convert_values(obj if isinstance(obj, dict) else obj.__dict__, True, memo)


def _convert_values(d: dict, frozen: bool, memo: dict[int, Any]) -> None:
    # Only plain containers need freezing (frozen ones are frozen all the
    # way down); thawing converts every container.
    kinds = _PLAIN if frozen else _CONTAINERS
    for k, v in list(d.items()):
        if type(v) in kinds:
            dict.__setitem__(d, k, _convert(v, frozen, memo))


def _convert(v: Any, frozen: bool, memo: dict[int, Any]) -> Any:
    """``v`` with its containers (stats, dicts, lists, tuples) frozen or
    plain: new containers (``memo`` keeps shared ones shared), frozen ones
    kept when freezing (they are frozen all the way down)."""
    t = type(v)
    if t not in _CONTAINERS:
        return v
    if id(v) in memo:
        return memo[id(v)]
    if frozen and t in _THAWED:
        return v
    if t is tuple:
        out = tuple(_convert(x, frozen, memo) for x in v)
        memo[id(v)] = out
        return out
    cls = _FROZEN.get(t, t) if frozen else _THAWED.get(t, t)
    if issubclass(cls, list):
        memo[id(v)] = out = cls()
        list.extend(out, [_convert(x, frozen, memo) for x in v])
    elif issubclass(cls, dict):
        memo[id(v)] = out = cls()
        dict.update(out, {k: _convert(x, frozen, memo) for k, x in v.items()})
    else:  # Stats or AttribDict
        memo[id(v)] = out = object.__new__(cls)
        out.__dict__.update(v.__dict__)
        _convert_values(out.__dict__, frozen, memo)
    return out


def _frozen_copy(stats: Stats) -> Stats:
    """A frozen copy of ``stats`` (a shallow one: its containers are
    copied as they are frozen; other values are shared, as ObsPy's
    ``Stats(header)`` shares them)."""
    new = object.__new__(Stats)
    new.__dict__.update(stats.__dict__)
    return _convert_stats(new, frozen=True, root=stats)


def _wrap(arr: np.ndarray, mask: np.ndarray | None, masked: bool) -> np.ndarray:
    if not masked:
        return arr
    return np.ma.MaskedArray(arr, mask=np.ma.nomask if mask is None else mask.copy())


def _emit(messages: Sequence[str]) -> None:
    for msg in dict.fromkeys(messages):
        warnings.warn(msg, UserWarning, stacklevel=4)


def _obspy_caller(depth: int = 2) -> bool:
    """Whether the method calling this (``depth - 1`` frames up) was
    called from ObsPy's own code.

    ObsPy's code (``Stream`` methods seis does not override, plotting,
    signal processing helpers) calls ``trim``, ``sort``, ``copy`` and the
    others for their effect in place; `_returned` gives it that effect, so
    that ObsPy keeps working on seis objects.
    """
    name = sys._getframe(depth).f_globals.get("__name__", "")
    return name == "obspy" or name.startswith("obspy.")


def _returned(obj: Any, new: Any, thaw: bool = True) -> Any:
    """What a method of ``obj`` returns for its result ``new``: ``new``, or,
    for a call from ObsPy's own code, which expects ObsPy's change in
    place, ``obj`` changed to ``new``: its stats and data (a trace), or its
    traces (a stream). With ``thaw``, new data it takes is a writable
    copy, as ObsPy's code may change it further; no array is written to."""
    if not _obspy_caller(3) or new is obj:
        return new
    if isinstance(obj, obspy.Stream):
        old = {id(tr) for tr in obj.traces}
        for tr in new.traces:
            if thaw and id(tr) not in old:
                _thaw(tr)
        obj.traces = list(new.traces)
        return obj
    obj.__dict__.update(new.__dict__)
    _thaw(obj)
    return obj


def _supported(traces: Sequence[obspy.Trace], masked: bool = True) -> bool:
    """Whether the kernels take every trace: float64, float32, int64,
    int32 or int16 data in native byte order, and (``masked=False``) no
    masked arrays. Otherwise ObsPy's code runs."""
    return all(
        tr.data.dtype in _KERNEL_DTYPES
        and (masked or not isinstance(tr.data, np.ma.MaskedArray))
        for tr in traces
    )


def _fallback(
    obj: Any,
    name: str,
    args: Sequence = (),
    kwargs: dict | None = None,
    *,
    result: bool = False,
) -> Any:
    """ObsPy's own method ``name`` on a copy of ``obj`` with writable data.

    Returns the copy as ObsPy's method left it, or (``result``) what the
    method returns; ``obj`` is not changed. The copy is a plain ObsPy
    object during the call, so ObsPy's code runs all the way down; traces
    ObsPy creates come back as seis traces, every array read-only.
    """
    kwargs = _options(name, kwargs or {})
    target = obj.copy()
    is_stream = isinstance(target, obspy.Stream)
    traces = list(target) if is_stream else [target]
    classes = {id(tr): type(tr) for tr in traces}
    container = type(target)
    try:
        for tr in traces:
            tr.__class__ = obspy.Trace
            tr.__dict__["stats"] = _thaw_stats(tr.stats)
            tr.data = tr.data.copy()
        if is_stream:
            target.__class__ = obspy.Stream
        out = getattr(target, name)(*args, **kwargs)
    finally:
        target.__class__ = container
        for tr in traces:
            tr.__class__ = classes[id(tr)]
    return _as_seis(out if result else target)


def _options(name: str, options: dict) -> dict:
    """``options`` for ObsPy's method ``name``: ``TypeError`` for
    ``inplace`` (removed: seis objects are immutable, even where ObsPy's
    method ignores unknown options), and copies of dicts and lists, which
    ObsPy's code may change (``simulate(seedresp=...)``)."""
    if "inplace" in options and name != "write":  # (a GSE2 writer option)
        raise TypeError(
            f"{name}() got an unexpected keyword argument 'inplace': seis objects "
            "are immutable; use the returned object"
        )
    return {
        k: copy.deepcopy(v) if isinstance(v, dict | list) else v
        for k, v in options.items()
    }


def _as_seis(obj: Any) -> Any:
    """``obj``, made by ObsPy's code on objects seis owns, as seis
    objects: plain traces become `Trace`, a plain stream a `Stream`, and
    every array is read-only. Other results are returned as they are."""
    if isinstance(obj, obspy.Stream):
        for tr in obj.traces:
            _own(tr)
        return obj if isinstance(obj, Stream) else Stream(traces=obj.traces)
    if isinstance(obj, obspy.Trace):
        _own(obj)
    return obj


def _own(tr: obspy.Trace) -> None:
    """Make ``tr``, a trace ObsPy's code made, a seis `Trace` with
    read-only data and frozen stats, keeping their values (``npts`` of a
    header-only trace too)."""
    if not isinstance(tr, Trace):
        tr.__class__ = Trace
    object.__setattr__(tr, "data", _read_only(tr.data))
    object.__setattr__(tr, "stats", _freeze_stats(tr.stats))


def _odd_precision(*times: Any) -> bool:
    """Whether a time bound has a ``UTCDateTime.precision`` other than the
    default 6 (ObsPy then rounds differences and comparisons to it; seis's
    time arithmetic assumes 6, so ObsPy's code runs). Trace start times
    always have the default (``Stats`` converts them)."""
    return any(
        isinstance(t, UTCDateTime) and t.precision != UTCDateTime.DEFAULT_PRECISION
        for t in times
    )


def _int_like(v: Any) -> bool:
    if isinstance(v, int | np.integer):
        return True
    return isinstance(v, float | np.floating) and math.isfinite(v) and v == int(v)


def _number(v: Any) -> bool:
    return isinstance(v, int | float | np.integer | np.floating) and not isinstance(
        v, bool
    )


class _Batch:
    """The traces an element-wise kernel processes, gathered once."""

    def __init__(self, traces: Sequence[obspy.Trace], skip_empty: bool) -> None:
        self.traces = list(traces)
        self.index: list[int] = []
        self.arrays: list[np.ndarray] = []
        self.masks: list[np.ndarray | None] = []
        self.masked: list[bool] = []
        for i, tr in enumerate(self.traces):
            if skip_empty and not len(tr.data):
                continue
            base, mask, masked = _split(tr.data)
            arr = base
            self.index.append(i)
            self.arrays.append(arr)
            self.masks.append(mask)
            self.masked.append(masked)

    def stat(self, name: str) -> np.ndarray:
        return np.array(
            [float(self.traces[i].stats[name]) for i in self.index], dtype=np.float64
        )

    def finish(
        self,
        result: dict,
        info: str,
        keep_mask: bool,
        unchanged: Sequence[bool] | None = None,
    ) -> list[Trace]:
        """New traces with the kernel outputs (the data of traces the
        kernel skipped or left ``unchanged``, read-only, is shared)."""
        if _debug_addresses is not None:
            _debug_addresses.extend(result.get("_input_addresses", []))
        processed = {i: k for k, i in enumerate(self.index)}
        outs: list[Trace] = []
        for i, tr in enumerate(self.traces):
            k = processed.get(i)
            if k is None or (unchanged is not None and unchanged[k]):
                out = _derive(tr, tr.data)
            else:
                mask, masked = (
                    (self.masks[k], self.masked[k]) if keep_mask else (None, False)
                )
                out = _derive(tr, _wrap(result["arrays"][k], mask, masked))
            if k is not None:
                out._internal_add_processing_info(info)
            outs.append(out)
        return outs


def _check_unmasked(traces: Sequence[obspy.Trace]) -> None:
    if any(np.ma.is_masked(tr.data) for tr in traces):
        raise NotImplementedError(_MASKED_MSG)


# --------------------------------------------------------------------------
# kernels on lists of traces
# --------------------------------------------------------------------------


def _detrend_spec(type: str, options: dict) -> dict | None:
    t = type.lower() if isinstance(type, str) else None
    if t == "simple" and not options:
        return {"method": "simple"}
    if t in ("linear", "constant", "demean") and set(options) <= {"bp"}:
        bp = options.get("bp", 0)
        bps = [bp] if np.ndim(bp) == 0 else list(np.ravel(bp))
        if not all(_int_like(b) for b in bps):
            return None
        return {"method": t, "breakpoints": [int(b) for b in bps]}
    if t == "polynomial" and set(options) <= {"order", "plot"}:
        order: Any = options.get("order")
        if not _int_like(order) or options.get("plot", False):
            return None
        return {"method": "polynomial", "order": int(order)}
    return None


def _detrend(traces, type, options):
    # Masked arrays: ObsPy raises for masked samples and returns masked
    # arrays for some types otherwise; its code handles them.
    if not _supported(traces, masked=False):
        return None
    spec = _detrend_spec(type, options)
    if spec is None:
        return None
    b = _Batch(traces, skip_empty=True)
    res = _rs.detrend_arrays(
        b.arrays,
        spec["method"],
        order=spec.get("order"),
        breakpoints=spec.get("breakpoints"),
        _debug_input_addresses=_debug_addresses is not None,
    )
    info = _processing_info("detrend", type=type, **options)
    return b.finish(res, info, keep_mask=False)


def _taper_spec(type: str, kwargs: dict) -> dict | None:
    t = type.lower() if isinstance(type, str) else None
    if t == "cosine":
        if not set(kwargs) <= {"p", "halfcosine", "sactaper"}:
            return None
        return {
            "window": "cosine",
            "halfcosine": bool(kwargs.get("halfcosine", True)),
            "sactaper": bool(kwargs.get("sactaper", False)),
        }
    if t not in _WINDOW_PARAMS:
        return None
    need = _WINDOW_PARAMS[t]
    if set(kwargs) != set(need) | (set(kwargs) & {"sym"}):
        return None
    if not all(_number(kwargs[k]) for k in need):
        return None
    spec: dict = {"window": t, "sym": bool(kwargs.get("sym", True))}
    spec.update({k: float(kwargs[k]) for k in need})
    return spec


def _taper(traces, max_percentage, type, max_length, side, kwargs):
    if not _supported(traces):
        return None
    spec = _taper_spec(type, kwargs)
    if spec is None or not isinstance(side, str):
        return None
    for v in (max_percentage, max_length):
        if v is not None and not _number(v):
            return None
    b = _Batch(traces, skip_empty=True)
    res = _rs.taper_arrays(
        b.arrays,
        b.stat("sampling_rate"),
        max_percentage=None if max_percentage is None else float(max_percentage),
        max_length=None if max_length is None else float(max_length),
        side=side.lower(),
        masks=b.masks,
        _debug_input_addresses=_debug_addresses is not None,
        **spec,
    )
    if res["shortened"].any():
        _emit(
            [
                "The requested taper is longer than the trace. The taper will be "
                "shortened to trace length."
            ]
        )
    info = _processing_info(
        "taper",
        max_percentage,
        type=type,
        max_length=max_length,
        side=side,
        **kwargs,
    )
    return b.finish(res, info, keep_mask=True)


def _filter_spec(type: str, args: tuple, options: dict) -> dict | None:
    t = type.lower() if isinstance(type, str) else None
    if t not in _BUTTERWORTH or args:
        return None
    freqs = ("freq",) if t in ("lowpass", "highpass") else ("freqmin", "freqmax")
    allowed = set(freqs) | {"corners", "zerophase", "ftype"}
    if not set(options) <= allowed or not set(freqs) <= set(options):
        return None
    if options.get("ftype", "butter") != "butter":
        return None
    if not all(_number(options[f]) for f in freqs):
        return None
    corners = options.get("corners", 4)
    if not _int_like(corners) or int(corners) < 0:
        return None
    spec: dict[str, Any] = {f: float(options[f]) for f in freqs}
    spec.update(kind=t, corners=int(corners), zerophase=bool(options.get("zerophase")))
    return spec


def _filter(traces, type, args, options):
    if not _supported(traces):
        return None
    spec = _filter_spec(type, args, options)
    if spec is None:
        return None
    _check_unmasked(traces)
    b = _Batch(traces, skip_empty=False)
    rates = b.stat("sampling_rate")
    kind = spec.pop("kind")
    res = _rs.filter_arrays(
        b.arrays,
        rates,
        kind,
        _debug_input_addresses=_debug_addresses is not None,
        **spec,
    )
    flags = res["became_highpass"]
    if flags.any():
        _emit(
            [
                f"Selected high corner frequency ({options['freqmax']}) of bandpass is "
                f"at or above Nyquist ({rates[k] * 0.5}). Applying a high-pass instead."
                for k in np.flatnonzero(flags)
            ]
        )
    info = _processing_info("filter", type, *args, **options)
    return b.finish(res, info, keep_mask=False)


def _calculus(traces, name, method, options):
    # Masked arrays: ObsPy's results (masks spreading in differentiate,
    # masked samples integrated as numbers) come from its code.
    if not _supported(traces, masked=False):
        return None
    # (ObsPy's cumtrapz takes and ignores any option, but not inplace.)
    _options(name, options)
    if name == "differentiate":
        ok = method.lower() == "gradient" and not options
    else:
        ok = method.lower() == "cumtrapz"
    if not ok:
        return None
    b = _Batch(traces, skip_empty=True)
    res = _rs.calculus_arrays(
        b.arrays,
        b.stat("delta"),
        name,
        _debug_input_addresses=_debug_addresses is not None,
    )
    info = _processing_info(name, method=method, **options)
    return b.finish(res, info, keep_mask=False)


def _masked_division(traces, norm) -> bool:
    """Whether numpy's masked in-place division would mask samples:
    unmasked samples ``a`` of masked arrays with ``|a| * tiny >= |norm|``
    (``norm`` None: the trace's largest absolute sample, which only an
    infinite sample reaches). ObsPy's code handles those traces."""
    tiny = np.finfo(np.float64).tiny
    for tr in traces:
        if isinstance(tr.data, np.ma.MaskedArray) and len(tr.data):
            a = np.abs(np.ma.compressed(tr.data).astype(np.float64))
            limit = np.inf if norm is None else abs(float(norm))
            if np.any(a * tiny >= limit):
                return True
    return False


def _normalize(traces, norm, info_norm=None):
    if not _supported(traces):
        return None
    if norm is not None and not _number(norm):
        return None
    if _masked_division(traces, norm):
        return None
    if norm is not None:
        if norm < 0:
            _emit(
                ["Normalizing with negative values is forbidden. Using absolute value."]
            )
    elif any(not len(tr.data) for tr in traces):
        raise ValueError(
            "zero-size array to reduction operation maximum which has no identity"
        )
    b = _Batch(traces, skip_empty=False)
    norms = None if norm is None else np.full(len(b.arrays), float(norm))
    res = _rs.normalize_arrays(
        b.arrays,
        norms=norms,
        masks=b.masks,
        _debug_input_addresses=_debug_addresses is not None,
    )
    skipped = res["skipped"]
    if skipped.any():
        _emit(
            [
                "Attempting to normalize by dividing through zero. This is not "
                "allowed and the data will thus not be changed."
            ]
        )
    info = _processing_info("normalize", norm=norm if info_norm is None else info_norm)
    return b.finish(res, info, keep_mask=True, unchanged=skipped)


# --------------------------------------------------------------------------
# trim, slice and merge
# --------------------------------------------------------------------------


def _bound(t: Any) -> tuple[int, int, float]:
    """``(kind, ns, seconds)`` of a trim bound as ``Trace.trim`` reads it."""
    if not t:
        return 0, 0, 0.0
    if isinstance(t, float | int):
        return 2, 0, float(t)
    if isinstance(t, UTCDateTime):
        return 1, t.ns, 0.0
    raise TypeError


def _gap_word(dtype: np.dtype, fill_value: Any) -> int:
    """The bits of one gap sample (``create_empty_data_chunk``)."""
    chunk = np.ma.getdata(create_empty_data_chunk(1, dtype, fill_value))
    return int(np.ascontiguousarray(chunk).view(_WORDS[dtype.itemsize])[0])


def _assemble_numpy(tr, pieces, fill_value):
    """Trimmed data from its pieces with numpy (dtypes and fills the Rust
    assembly does not handle)."""
    parts = []
    for kind, a, b in pieces:
        if kind == 0:
            parts.append(tr.data[a:b])
        else:
            parts.append(create_empty_data_chunk(a, tr.data.dtype, fill_value))
    return np.ma.concatenate(parts)


def _trim(
    traces: Sequence[obspy.Trace],
    starttime,
    endtime,
    pad,
    nearest_sample,
    fill_value,
) -> list[tuple[UTCDateTime, np.ndarray]]:
    """New start times and data of the trimmed traces (``Trace.trim``
    without the bookkeeping). Data that is one run of input samples is a
    view of them (read-only, as every trace's data); padded data is new."""
    if (
        isinstance(starttime, UTCDateTime)
        and isinstance(endtime, UTCDateTime)
        and starttime > endtime
    ):
        raise ValueError("startime is larger than endtime")
    sk, sns, ssec = _bound(starttime)
    ek, ens, esec = _bound(endtime)
    n = len(traces)
    starts = np.fromiter((tr.stats.starttime.ns for tr in traces), np.int64, n)
    npts = np.fromiter((len(tr.data) for tr in traces), np.int64, n)
    rates = np.fromiter((tr.stats.sampling_rate for tr in traces), np.float64, n)
    masked = np.fromiter(
        (isinstance(tr.data, np.ma.MaskedArray) for tr in traces), bool, n
    )
    plan = _rs.trim_plans(
        starts,
        npts,
        rates,
        masked,
        start_kind=sk,
        start_ns=sns,
        start_seconds=ssec,
        end_kind=ek,
        end_ns=ens,
        end_seconds=esec,
        pad=bool(pad),
        nearest_sample=bool(nearest_sample),
    )
    off, kind, a, b = plan["offsets"], plan["kind"], plan["a"], plan["b"]
    filled = pad is True and fill_value is not None
    # A two-value fill interpolates across each gap (create_empty_data_chunk).
    repeat = not (isinstance(fill_value, list | tuple) and len(fill_value) == 2)
    out: list = [None] * n
    rust: list[int] = []
    for i, tr in enumerate(traces):
        lo, hi = off[i], off[i + 1]
        pieces = list(
            zip(kind[lo:hi].tolist(), a[lo:hi].tolist(), b[lo:hi].tolist(), strict=True)
        )
        dtype = tr.data.dtype
        if not pieces:
            data = np.empty(0, dtype=dtype)
            if plan["masked"][i]:
                data = tr.data[0:0]
            out[i] = data
        elif len(pieces) == 1 and pieces[0][0] == 0:
            out[i] = tr.data[pieces[0][1] : pieces[0][2]]
        elif (
            dtype.kind in "biuf"
            and dtype.itemsize in _WORDS
            and (all(p[0] == 0 for p in pieces) or (dtype.isnative and repeat))
        ):
            rust.append(i)
        else:
            data = _assemble_numpy(tr, pieces, fill_value)
            out[i] = data if plan["masked"][i] else np.ma.getdata(data)
    if rust:
        words, masks, wants, gaps, offs, kinds, aa, bb = [], [], [], [], [0], [], [], []
        for i in rust:
            tr = traces[i]
            base, mask, _ = _split(tr.data)
            words.append(np.ascontiguousarray(base).view(_WORDS[base.dtype.itemsize]))
            masks.append(mask)
            # Filled output with nothing masked is the plain data (ObsPy's
            # filled() of an array without a mask): no mask to build.
            wants.append(bool(plan["masked"][i]) and not (filled and mask is None))
            has_gap = bool((kind[off[i] : off[i + 1]] == 1).any())
            gaps.append(_gap_word(base.dtype, fill_value) if has_gap else 0)
            lo, hi = off[i], off[i + 1]
            kinds.append(kind[lo:hi])
            aa.append(a[lo:hi])
            bb.append(b[lo:hi])
            offs.append(offs[-1] + hi - lo)
        datas, mks = _rs.assemble_arrays(
            words,
            np.array(offs, dtype=np.int64),
            np.concatenate(kinds),
            np.concatenate(aa),
            np.concatenate(bb),
            gaps,
            wants,
            masks=masks,
            gap_masked=fill_value is None,
        )
        for i, d, m in zip(rust, datas, mks, strict=True):
            data = d.view(traces[i].data.dtype)
            out[i] = np.ma.MaskedArray(data, mask=m) if m is not None else data
    result = []
    for i, data in enumerate(out):
        if filled and isinstance(data, np.ma.MaskedArray):
            data = data.filled()
        result.append((UTCDateTime(ns=int(plan["start"][i])), data))
    return result


def _apply_trim(traces, results, info):
    outs = []
    for tr, (start, data) in zip(traces, results, strict=True):
        out = _derive(tr, data, starttime=start)
        out._internal_add_processing_info(info)
        outs.append(out)
    return outs


def _stream_bounds(st: obspy.Stream, starttime, endtime, nearest_sample, name: str):
    """``Stream.trim``/``slice``: bounds moved to the first trace's samples."""
    if nearest_sample:
        tr = st.traces[0]
        try:
            if starttime is not None:
                delta = compatibility.round_away(
                    (starttime - tr.stats.starttime) * tr.stats.sampling_rate
                )
                starttime = tr.stats.starttime + delta * tr.stats.delta
            if endtime is not None:
                delta = compatibility.round_away(
                    (endtime - tr.stats.endtime) * tr.stats.sampling_rate
                )
                endtime = tr.stats.endtime + delta * tr.stats.delta
        except TypeError:
            msg = (
                "starttime and endtime must be UTCDateTime objects or None for this "
                f"call to Stream.{name}()"
            )
            raise TypeError(msg) from None
    return starttime, endtime


def _merge(st: obspy.Stream, method, fill_value, interpolation_samples, kwargs):
    """``Stream.merge`` as a list of traces, or ``None`` when ObsPy must do
    it (dtypes or fills not in Rust)."""
    if set(kwargs) - {"misalignment_threshold"}:
        bad = next(iter(set(kwargs) - {"misalignment_threshold"}))
        raise TypeError(f"merge() got an unexpected keyword argument '{bad}'")
    thr = float(kwargs.get("misalignment_threshold", 1e-2))
    if not _int_like(method) or not _int_like(interpolation_samples):
        return None
    traces = [tr for tr in st.traces if tr.stats.npts]
    if not traces:
        return []
    try:
        obspy.Stream._merge_checks(obspy.Stream(traces=traces))
    except Exception:
        if int(method) == -1:
            return None  # ObsPy's clean-up alone does not check
        raise
    if any(tr.data.dtype not in _KERNEL_DTYPES for tr in traces):
        return None
    if isinstance(fill_value, str) and fill_value in ("latest", "interpolate"):
        fill_kind = fill_value
    elif fill_value is None:
        fill_kind = "masked"
    elif _number(fill_value):
        fill_kind = "value"
    else:
        return None
    keys = [
        (tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
        for tr in traces
    ]
    rank = {k: r for r, k in enumerate(sorted(set(keys)))}
    groups = np.array([rank[k] for k in keys], dtype=np.int64)
    by_dtype: dict[np.dtype, list[int]] = {}
    for i, tr in enumerate(traces):
        by_dtype.setdefault(tr.data.dtype, []).append(i)
    outputs = []
    for dtype, idx in by_dtype.items():
        fv = None
        if fill_kind == "value":
            t = np.ones(1, dtype=dtype)
            t *= fill_value
            fv = t[0].item()
        splits = [_split(traces[i].data) for i in idx]
        res = _rs.merge_arrays(
            [np.ascontiguousarray(s[0]) for s in splits],
            [s[1] for s in splits],
            [s[2] for s in splits],
            np.array([traces[i].stats.starttime.ns for i in idx], dtype=np.int64),
            np.array([traces[i].stats.sampling_rate for i in idx], dtype=np.float64),
            groups[idx],
            method=int(method),
            fill_kind=fill_kind,
            fill_value=fv,
            interpolation_samples=int(interpolation_samples),
            misalignment_threshold=thr,
        )
        for k in range(len(res["data"])):
            src = idx[int(res["source"][k])]
            outputs.append(
                (
                    not res["several"][k],
                    int(groups[src]),
                    len(outputs),
                    src,
                    int(res["start"][k]),
                    bool(res["unchanged"][k]),
                    res["data"][k],
                    res["mask"][k],
                )
            )
    outputs.sort(key=lambda o: o[:3])
    return [(traces[o[3]], o[4], o[5], o[6], o[7]) for o in outputs]


# --------------------------------------------------------------------------
# public classes
# --------------------------------------------------------------------------


@cite(*OBSPY)
class Trace(obspy.Trace):
    """An immutable ObsPy `~~obspy.core.trace.Trace` whose processing runs in Rust.

    A drop-in subclass: ``isinstance(tr, obspy.Trace)`` holds and ObsPy's
    methods and arguments work. Unlike ObsPy, a trace is immutable: every
    method returns a new trace (or stream) and leaves this one unchanged,
    ``tr.data`` is read-only (writing to it raises ``ValueError``) and
    ``tr.stats`` is immutable (setting a field raises ``TypeError``; use
    `replace_stats()`). ``tr.data`` cannot be assigned: for new data make
    a new trace, ``Trace(data=x, header=tr.stats)``, which holds a
    read-only view of ``x`` (``x`` itself stays writable) and sets
    ``npts`` to its length. ``detrend``, ``taper``, ``filter``,
    ``differentiate``, ``integrate``, ``normalize``, ``trim``,
    ``remove_response`` and ``remove_sensitivity`` run in Rust and take
    ``legacy_obspy=False``: ``True`` runs ObsPy's own code, reproducing
    the ObsPy behaviours seis fixes (see the user guide). Their options
    not implemented in Rust (e.g. ``detrend("spline")``, Chebyshev or FIR
    filters, ``chebwin`` and ``dpss`` tapers), and ObsPy's other methods
    that change a trace (``resample``, ``decimate``, ``interpolate``,
    ``simulate``, ``trigger``, ...), run ObsPy's code on a copy.

    The Rust kernels read float64, float32, int64, int32 and int16 data in
    native byte order; other dtypes run ObsPy's code.

    Parameters
    ----------
    data : numpy.ndarray, optional
        The samples, a 1-D array or masked array (by default an empty
        float64 array), held as a read-only view: no samples are copied and
        ``data`` itself stays writable.
    header : dict or obspy.core.trace.Stats, optional
        The header fields, as in ObsPy, e.g. another trace's ``tr.stats``.
        ``npts`` is set to the length of ``data`` (0 for an empty
        array); without ``data``, the header's ``npts`` is kept (a
        header-only trace).

    Notes
    -----
    The data is read-only, not locked: code that deliberately re-enables
    writing (``tr.data.flags.writeable = True``) is responsible for what
    it changes.

    Calls from ObsPy's own code (``Stream`` methods seis does not
    override, ObsPy's signal processing helpers, plotting) still change
    the trace in place, as ObsPy expects, so that ObsPy keeps working on
    seis traces. Pass `to_obspy()` copies to other code that changes
    traces in place (e.g. SeisBench).

    See Also
    --------
    Stream : The stream of these traces.
    from_obspy : A seis trace from an ObsPy one, without copying data.
    """

    @cite("virtanen2020")
    def detrend(self, type="simple", *, legacy_obspy=False, **options):
        """Remove a trend from the data.

        ``"simple"``, ``"linear"`` (``bp`` breakpoints),
        ``"constant"``/``"demean"`` and ``"polynomial"`` (``order``) run in
        Rust; other types (e.g. ``"spline"``), other options and masked data
        run ObsPy's code. See `obspy.core.trace.Trace.detrend()`.

        Parameters
        ----------
        type : str, default "simple"
            The method, as in ObsPy (case-insensitive): ``"simple"``
            subtracts the line through the first and last samples,
            ``"linear"`` a least-squares line, ``"constant"`` or
            ``"demean"`` the mean, ``"polynomial"`` a polynomial of order
            ``order``; ``"spline"`` runs ObsPy's code.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **options
            The method's options, as in ObsPy: ``bp`` (integer breakpoints,
            sample indices) for ``"linear"`` (``"constant"`` and ``"demean"``
            accept it but subtract one mean over the whole trace); an integer
            ``order`` for ``"polynomial"``
            (``plot=True`` runs ObsPy's code).

        Returns
        -------
        Trace
            A new detrended trace; this one is unchanged.
        """
        out = None if legacy_obspy else _detrend([self], type, options)
        if out is None:
            return _returned(self, _fallback(self, "detrend", (type,), options))
        return _returned(self, out[0])

    @cite("virtanen2020")
    def taper(
        self,
        max_percentage,
        type="hann",
        max_length=None,
        side="both",
        *,
        legacy_obspy=False,
        **kwargs,
    ):
        """Taper the ends of the trace.

        The windows ``"cosine"``, ``"barthann"``, ``"bartlett"``,
        ``"blackman"``, ``"blackmanharris"``, ``"bohman"``, ``"boxcar"``,
        ``"flattop"``, ``"gaussian"``, ``"general_gaussian"``,
        ``"hamming"``, ``"hann"``, ``"kaiser"``, ``"nuttall"``,
        ``"parzen"`` and ``"triang"`` run in Rust; others (``"chebwin"``,
        ``"dpss"``) run ObsPy's code. See `obspy.core.trace.Trace.taper()`.

        Parameters
        ----------
        max_percentage : float or None
            Length of the taper at each end as a fraction of the trace (0 to
            0.5); ``None`` sets no limit by fraction.
        type : str, default "hann"
            The window, as in ObsPy (case-insensitive).
        max_length : float, optional
            Length of the taper at each end in s. With both limits the shorter
            taper is used; with neither the whole trace is tapered.
        side : str, default "both"
            Taper ``"both"`` ends, only the ``"left"`` or only the ``"right"``.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **kwargs
            The window's options, as in ObsPy: ``halfcosine`` and ``sactaper``
            for ``"cosine"``, ``std`` for ``"gaussian"``, ``p`` and ``sig`` for
            ``"general_gaussian"``, ``beta`` for ``"kaiser"``, and ``sym``.

        Returns
        -------
        Trace
            A new tapered trace; this one is unchanged.

        Raises
        ------
        ValueError
            If ``side`` is not ``"both"``, ``"left"`` or ``"right"``.

        Warns
        -----
        UserWarning
            If the requested taper is longer than the trace (it is shortened
            to the trace's length).
        """
        args = (max_percentage, type, max_length, side)
        out = None if legacy_obspy else _taper([self], *args, kwargs)
        if out is None:
            return _returned(self, _fallback(self, "taper", args, kwargs))
        return _returned(self, out[0])

    @cite("virtanen2020")
    def filter(self, type, *args, legacy_obspy=False, **options):
        r"""Filter the data.

        Butterworth ``bandpass``, ``bandstop``, ``lowpass`` and ``highpass``
        with keyword frequencies run in Rust; other filters (Chebyshev, FIR)
        and frequencies given positionally run ObsPy's code. See
        `obspy.core.trace.Trace.filter()`.

        Parameters
        ----------
        type : str
            The filter, as in ObsPy (case-insensitive), e.g. ``"bandpass"``.
        *args : float
            The filter frequencies (Hz) given positionally, as in ObsPy.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **options
            The filter's options, as in ObsPy: ``freq`` (Hz) for ``lowpass``
            and ``highpass``, ``freqmin`` and ``freqmax`` (Hz) for
            ``bandpass`` and ``bandstop``, ``corners`` (default 4) and
            ``zerophase`` (default False).

        Returns
        -------
        Trace
            A new filtered trace; this one is unchanged.

        Raises
        ------
        NotImplementedError
            If the data has masked samples, as in ObsPy.

        Warns
        -----
        UserWarning
            If the high corner of a bandpass is at or above the Nyquist
            frequency (a high-pass is applied instead), as in ObsPy.

        Notes
        -----
        The Butterworth filter of order $N$ (``corners``; $2N$ for
        ``bandpass`` and ``bandstop``) is designed as SciPy's ``iirfilter``
        designs it: the analogue prototype with
        $|H_N(i\Omega)|^2 = 1 / (1 + \Omega^{2N})$, each corner $f_c$ (Hz)
        prewarped to

        $$
        \Omega_c = \frac{2}{\Delta t}\tan(\pi f_c \Delta t),
        $$

        the bilinear transform $s = (2/\Delta t)(z - 1)/(z + 1)$
        ($\Delta t$ the sample interval, s), and second-order sections
        applied with zero initial state. With ``zerophase=True`` the
        sections run forwards and then backwards (without padding, as in
        ObsPy), so the response is
        $|H(f)|^2$: no phase shift, twice the order, $-6$ dB at the corners.
        See [About waveform processing](../about/waveform.qmd#method).
        """
        out = None if legacy_obspy else _filter([self], type, args, options)
        if out is None:
            return _returned(self, _fallback(self, "filter", (type, *args), options))
        return _returned(self, out[0])

    def differentiate(self, method="gradient", *, legacy_obspy=False, **options):
        """Differentiate the data with respect to time (``np.gradient``).

        ``"gradient"`` without options runs in Rust; masked data runs ObsPy's
        code. See `obspy.core.trace.Trace.differentiate()`.

        Parameters
        ----------
        method : str, default "gradient"
            The method, as in ObsPy (case-insensitive): ``"gradient"``,
            central differences inside and first differences at the ends.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **options
            Options of the method, passed to ObsPy's code (which then runs).

        Returns
        -------
        Trace
            A new differentiated trace (data units per s); this one is unchanged.
        """
        out = (
            None
            if legacy_obspy
            else _calculus([self], "differentiate", method, options)
        )
        if out is None:
            return _returned(self, _fallback(self, "differentiate", (method,), options))
        return _returned(self, out[0])

    @cite("virtanen2020")
    def integrate(self, method="cumtrapz", *, legacy_obspy=False, **options):
        """Integrate the data with respect to time (cumulative trapezoid).

        ``"cumtrapz"`` runs in Rust; other methods (``"spline"``) and masked
        data run ObsPy's code. See `obspy.core.trace.Trace.integrate()`.

        Parameters
        ----------
        method : str, default "cumtrapz"
            The method, as in ObsPy (case-insensitive): ``"cumtrapz"``, the
            trapezoidal rule starting from zero, or ``"spline"``.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **options
            Options of the method, as in ObsPy (e.g. the spline order ``k``
            for ``"spline"``).

        Returns
        -------
        Trace
            A new integrated trace (data units times s); this one is unchanged.
        """
        out = None if legacy_obspy else _calculus([self], "integrate", method, options)
        if out is None:
            return _returned(self, _fallback(self, "integrate", (method,), options))
        return _returned(self, out[0])

    def normalize(self, norm=None, *, legacy_obspy=False):
        """Divide the data by ``|norm|`` or by the largest absolute sample.

        Integer data becomes float64, as in ObsPy. See
        `obspy.core.trace.Trace.normalize()`.

        Parameters
        ----------
        norm : float, optional
            Divide by ``|norm|`` (a negative value warns); by default by the
            trace's largest absolute sample. A zero divisor (given, or an
            all-zero trace) warns and leaves the data unchanged.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).

        Returns
        -------
        Trace
            A new normalized trace; this one is unchanged.

        Raises
        ------
        ValueError
            If the trace is empty and ``norm`` is None, as in ObsPy.

        Warns
        -----
        UserWarning
            If ``norm`` is negative (its absolute value is used) or the divisor
            is zero (the data is not changed), as in ObsPy.
        """
        if legacy_obspy:
            return _returned(self, _fallback(self, "normalize", (norm,)))
        if norm is not None and _number(norm) and not norm:
            # ObsPy warns and returns before touching the data.
            out = _derive(self, self.data)
            _emit(
                [
                    "Attempting to normalize by dividing through zero. This is "
                    "not allowed and the data will thus not be changed."
                ]
            )
            out._internal_add_processing_info(_processing_info("normalize", norm=norm))
            return _returned(self, out)
        res = _normalize([self], norm)
        if res is None:
            return _returned(self, _fallback(self, "normalize", (norm,)))
        return _returned(self, res[0])

    def trim(
        self,
        starttime=None,
        endtime=None,
        pad=False,
        nearest_sample=True,
        fill_value=None,
        *,
        legacy_obspy=False,
    ):
        """Cut the trace to ``starttime``-``endtime``.

        See `obspy.core.trace.Trace.trim()`. Data that is one run of the
        trace's samples is a view of them (no samples are copied); padded
        data is a new array. Bounds whose `obspy.UTCDateTime` precision is
        not the default 6 run ObsPy's code.

        Parameters
        ----------
        starttime : obspy.UTCDateTime or float, optional
            The new start; a number is seconds after the trace's start. By
            default the trace's start.
        endtime : obspy.UTCDateTime or float, optional
            The new end; a number is seconds before the trace's end. By default
            the trace's end.
        pad : bool, default False
            Allow bounds outside the trace, filling the samples there with
            ``fill_value``.
        nearest_sample : bool, default True
            Select the samples nearest the bounds; False selects the inner
            ones (the next sample after ``starttime``, the previous sample
            before ``endtime``).
        fill_value : int, float or None, default None
            Value of padded samples; ``None`` makes the data a masked array
            when samples are padded, as in ObsPy.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).

        Returns
        -------
        Trace
            A new trimmed trace; this one is unchanged.

        Raises
        ------
        ValueError
            If ``starttime`` is after ``endtime``.
        """
        args = (starttime, endtime, pad, nearest_sample, fill_value)
        if legacy_obspy or _odd_precision(starttime, endtime):
            return _returned(self, _fallback(self, "trim", args))
        info = _processing_info("trim", *args)
        return _returned(self, _apply_trim([self], _trim([self], *args), info)[0])

    def slice(self, starttime=None, endtime=None, nearest_sample=True):
        """Return a new trace that views this trace's data between two times.

        The new trace's data is a view of this trace's (as in ObsPy); this
        trace is not changed. See `obspy.core.trace.Trace.slice()`.

        Parameters
        ----------
        starttime : obspy.UTCDateTime or float, optional
            The start of the slice; a number is seconds after the trace's
            start. By default the trace's start.
        endtime : obspy.UTCDateTime or float, optional
            The end of the slice; a number is seconds before the trace's end.
            By default the trace's end.
        nearest_sample : bool, default True
            Select the samples nearest the bounds; False selects the inner
            ones (the next sample after ``starttime``, the previous sample
            before ``endtime``).

        Returns
        -------
        Trace
            A new trace whose data is a view of this trace's.

        Raises
        ------
        ValueError
            If ``starttime`` is after ``endtime``.
        """
        if _odd_precision(starttime, endtime):
            return _fallback(
                self, "slice", (starttime, endtime, nearest_sample), result=True
            )
        res = _trim([self], starttime, endtime, False, nearest_sample, None)
        info = _processing_info(
            "trim", starttime=starttime, endtime=endtime, nearest_sample=nearest_sample
        )
        return _apply_trim([self], res, info)[0]

    def remove_response(
        self,
        inventory=None,
        output="VEL",
        water_level=60,
        pre_filt=None,
        zero_mean=True,
        taper=True,
        taper_fraction=0.05,
        plot=False,
        fig=None,
        *,
        legacy_obspy=False,
        **kwargs,
    ):
        r"""Deconvolve the instrument response.

        The response is evaluated and removed in Rust; ``plot``, masked or
        complex data and parameter values seis does not handle run ObsPy's
        code. See `obspy.core.trace.Trace.remove_response()`.

        Parameters
        ----------
        inventory : obspy.Inventory, Network or list, optional
            The station metadata to find the response in: an
            `obspy.Inventory` (an `seis.inventory.Inventory` too), a
            ``Network`` or a list of them; by default the response attached
            as ``stats.response``. It is not modified. Read a file with
            ``seis.read_inventory(path)`` first.
        output : str, default "VEL"
            The output, as in ObsPy: ``"DISP"`` (m), ``"VEL"`` (m/s),
            ``"ACC"`` (m/s²) or ``"DEF"`` (the response's own units). These
            units hold for motion sensors; for other inputs (e.g. pressure)
            ``"VEL"`` gives the response's own units as ``"DEF"`` does, and
            ``"DISP"`` and ``"ACC"`` raise ``ValueError``.
        water_level : float or None, default 60
            Water level of the inverse spectrum (dB); ``None`` for none.
        pre_filt : sequence of float, optional
            Corner frequencies ``(f1, f2, f3, f4)`` (Hz, ``f1 < f2 <= f3 <
            f4``) of a cosine taper applied in the frequency domain before
            deconvolution: one between ``f2`` and ``f3``, zero below ``f1``
            and above ``f4``. None or an empty sequence applies none.
        zero_mean : bool, default True
            Subtract the mean before deconvolution.
        taper : bool, default True
            Apply a cosine taper in the time domain before deconvolution.
        taper_fraction : float, default 0.05
            Fraction of the trace the cosine taper spans (0 to 1).
        plot : bool or str, default False
            Plot the processing steps (or save the plot to this file name), as
            in ObsPy; runs ObsPy's code.
        fig : matplotlib.figure.Figure, optional
            The figure to plot into, as in ObsPy.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **kwargs
            ``start_stage``, ``end_stage`` (int) and
            ``hide_sensitivity_mismatch_warning`` (bool), as in ObsPy's
            `obspy.core.inventory.response.Response.get_evalresp_response()`.

        Returns
        -------
        Trace
            A new trace in the ``output`` units; this one is unchanged.

        Raises
        ------
        ValueError
            If no response is found for the trace, or for an ``output`` other
            than the four above, a non-finite ``water_level``, a ``pre_filt``
            that is not four finite frequencies in the order above, or, with
            ``taper=True``, a ``taper_fraction`` outside 0 to 1.
        TypeError
            For any other keyword in ``**kwargs``, a ``stats.response``
            that is not an ObsPy ``Response``, or a file name as
            ``inventory``.

        Notes
        -----
        As in ObsPy, the demeaned and tapered trace is zero-padded and
        Fourier transformed ($U(f)$), and its spectrum is divided by the
        response $H(f)$ (counts per ``output`` unit, input units in cm, mm or
        nm scaled to m) after the water level
        $w$ (dB) has raised the response's amplitude, keeping its phase, to
        at least

        $$
        h_w = 10^{-w/20} \max_f |H(f)|,
        $$

        giving $\tilde H(f)$; the output spectrum is
        $V(f) = T(f)\,U(f)/\tilde H(f)$, where $T(f)$ is the ``pre_filt``
        cosine taper (1 between $f_2$ and $f_3$, falling as a half cosine
        to 0 at $f_1$ and $f_4$). Where $H(f) = 0$ the inverse is set to 0
        with a water level; with ``water_level=None`` only the 0 Hz value
        is set to 0 and the rest is divided directly, as in ObsPy. See
        [About instrument responses](../about/inventory.qmd#method).
        """
        from seis.waveform import _response

        _response.check_inventory(inventory)
        new = _response.run(
            self,
            "remove_response",
            lambda out: out[0],
            not legacy_obspy and not plot,
            inventory,
            (
                output,
                water_level,
                pre_filt,
                zero_mean,
                taper,
                taper_fraction,
                plot,
                fig,
            ),
            kwargs,
        )
        return _returned(self, new)

    def remove_sensitivity(self, inventory=None, *, legacy_obspy=False):
        """Divide the data by the overall instrument sensitivity.

        Masked or complex data and inventory arguments seis does not handle
        run ObsPy's code. See `obspy.core.trace.Trace.remove_sensitivity()`.

        Parameters
        ----------
        inventory : obspy.Inventory, Network or list, optional
            The station metadata to find the response in: an
            `obspy.Inventory` (an `seis.inventory.Inventory` too), a
            ``Network`` or a list of them; by default the response attached
            as ``stats.response``. It is not modified. Read a file with
            ``seis.read_inventory(path)`` first.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).

        Returns
        -------
        Trace
            A new trace divided by its sensitivity; this one is unchanged.

        Raises
        ------
        ValueError
            If no response is found for the trace or it has no instrument
            sensitivity.
        TypeError
            For a file name as ``inventory``.
        """
        from seis.waveform import _response

        _response.check_inventory(inventory)
        new = _response.run(
            self,
            "remove_sensitivity",
            lambda out: out[0],
            not legacy_obspy,
            inventory,
        )
        return _returned(self, new)

    # ----------------------------------------------------------------------
    # read-only data, copies

    def __init__(self, data=None, header=None):
        if header is not None:
            # ObsPy keeps the header's npts: it is the data's length (a
            # header-only trace, without data, keeps it), so that
            # Trace(data=x, header=tr.stats) is consistent. Another trace's
            # stats give their sampling rate, not 1 / delta (49 Hz would
            # become 49.00000000000001).
            fields = dict(header)
            if isinstance(header, Stats):
                del fields["delta"]
            if isinstance(data, np.ndarray):
                fields["npts"] = data.size
            header = fields
        super().__init__(np.array([]) if data is None else data, header)
        # (ObsPy stores the data without __setattr__.)
        object.__setattr__(self, "data", _read_only(self.data))

    def __setattr__(self, key, value):
        if key in ("stats", "meta", "id"):
            if not _obspy_caller():
                raise TypeError(
                    f"seis trace stats are immutable: setting tr.{key} would change "
                    "them; use tr.replace_stats(...) for a new trace with changed "
                    "stats"
                )
            if key == "stats":  # (ObsPy's code: frozen, as every seis trace's)
                return object.__setattr__(self, key, _frozen_copy(value))
            return super().__setattr__(key, value)
        if key != "data":
            return super().__setattr__(key, value)
        if not _obspy_caller():
            raise TypeError(_NEW_DATA.format("setting tr.data"))
        # ObsPy's code, which expects its change in place.
        value = _stored(self, value)
        if len(value) != self.stats.npts:
            Stats.__setitem__(self.stats, "npts", len(value))
        object.__setattr__(self, key, value)

    def __delattr__(self, key):
        if key == "data" and not _obspy_caller():
            raise TypeError(_NEW_DATA.format("'del tr.data'"))
        if key in ("stats", "meta", "id") and not _obspy_caller():
            raise TypeError(
                f"seis traces are immutable: 'del tr.{key}' would change the trace"
            )
        return super().__delattr__(key)

    def __setstate__(self, state):
        # Unpickling and deepcopy: the data is read-only again, the stats
        # frozen (pickles of plain stats too).
        self.__dict__.update(state)
        if "data" in state:
            object.__setattr__(self, "data", _read_only(state["data"]))
        if type(state.get("stats")) not in (_FrozenStats, type(None)):
            object.__setattr__(self, "stats", _frozen_copy(state["stats"]))

    def _internal_add_processing_info(self, info):
        # ObsPy's, into a new frozen list (for seis's new traces and ObsPy's
        # code changing a trace in place).
        proc = self.stats.__dict__.get("processing", [])
        if len(proc) == self._max_processing_info - 1:
            warnings.warn(
                "List of processing information in Trace.stats.processing reached "
                f"maximal length of {self._max_processing_info} entries.",
                stacklevel=2,
            )
        if len(proc) < self._max_processing_info:
            self.stats.__dict__["processing"] = _FrozenList([*proc, info])

    def replace_stats(self, **changes):
        """Return a new trace with changed stats and this trace's data.

        The data array is shared, not copied. The changes are set as
        ObsPy's `obspy.core.trace.Stats` sets fields: ``starttime``,
        ``sampling_rate`` and ``delta`` update ``endtime`` (and each
        other), ``component`` sets the last letter of ``channel``, and
        keys ObsPy does not know are added. The new stats are immutable
        too. A new ``sampling_rate`` or ``delta`` relabels the samples: it
        does not resample them (see `resample()`), and ``starttime`` stays.
        ``npts`` follows the data: it may only be given as the data's
        length (or, for a header-only trace, its own ``npts``).

        Parameters
        ----------
        **changes
            The stats fields to set, e.g. ``station="ABC"`` or
            ``starttime=obspy.UTCDateTime(2024, 1, 1)``.

        Returns
        -------
        Trace
            A new trace; this one is unchanged.

        Raises
        ------
        ValueError
            If ``npts`` is not the length of the data, or ``delta`` and
            ``sampling_rate`` are both given and disagree.
        AttributeError
            For ``endtime``, which follows from ``starttime``, ``npts`` and
            ``sampling_rate``, as in ObsPy.

        Examples
        --------
        ```python
        import seis

        tr = seis.read()[0]
        tr = tr.replace_stats(station="ABC", sampling_rate=50.0)
        ```
        """
        data, stats = self.data, self.stats  # (one pair, read once)
        new = _replaced(stats, changes)
        # A header-only trace (no data) keeps its own npts.
        n = len(data)
        if "npts" in changes and new.npts != n and (n or new.npts != stats.npts):
            raise ValueError(
                f"npts: {changes['npts']!r} is not the length of the data ({n}); "
                "npts follows the data"
            )
        if "delta" in changes and "sampling_rate" in changes:
            delta = float(changes["delta"])
            rate = 1.0 / delta if delta else 0.0  # (ObsPy's zero rate)
            if not math.isclose(rate, float(changes["sampling_rate"]), rel_tol=1e-9):
                raise ValueError(
                    f"delta ({changes['delta']}) and sampling_rate "
                    f"({changes['sampling_rate']}) disagree; give one of them"
                )
        return _new_trace(self, data, new)

    def copy(self):
        """Return a copy of the trace.

        The copy has its own stats and shares this trace's read-only data
        (no samples are copied). Use ``copy.deepcopy`` for a copy of the
        samples too.

        Returns
        -------
        Trace
            The copy.
        """
        new = _view_as(self, type(self), self.data)
        if _obspy_caller():
            _thaw(new)  # ObsPy's code copies to change the copy in place.
        return new

    def write(self, filename, format=None, **kwargs):
        """Write the trace to a file with ObsPy's writers.

        ObsPy's writer gets a copy with writable data: some writers change
        the trace they are given (GSE2 compresses the samples in place,
        SEG-Y adds headers to the stats). This trace is unchanged.

        Parameters
        ----------
        filename : str or file-like
            The file to write.
        format : str, optional
            The format, as in `obspy.core.trace.Trace.write()`.
        **kwargs
            The writer's options.

        Returns
        -------
        None
            Nothing; the file is written.
        """
        _fallback(self, "write", (filename, format), kwargs, result=True)

    # ----------------------------------------------------------------------
    # ObsPy's other methods that change a trace, on a copy

    def resample(self, *args, **kwargs):
        """Resample the data in the frequency domain, with ObsPy's code.

        See `obspy.core.trace.Trace.resample()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Trace
            A new resampled trace; this one is unchanged.
        """
        return _returned(self, _fallback(self, "resample", args, kwargs))

    def decimate(self, *args, **kwargs):
        """Downsample the data by an integer factor, with ObsPy's code.

        See `obspy.core.trace.Trace.decimate()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Trace
            A new decimated trace; this one is unchanged.
        """
        return _returned(self, _fallback(self, "decimate", args, kwargs))

    def interpolate(self, *args, **kwargs):
        """Interpolate the data to a new sampling rate, with ObsPy's code.

        See `obspy.core.trace.Trace.interpolate()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Trace
            A new interpolated trace; this one is unchanged.
        """
        return _returned(self, _fallback(self, "interpolate", args, kwargs))

    def simulate(self, *args, **kwargs):
        """Correct for a response and simulate another, with ObsPy's code.

        See `obspy.core.trace.Trace.simulate()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Trace
            A new trace with the simulated response; this one is unchanged.
        """
        return _returned(self, _fallback(self, "simulate", args, kwargs))

    def trigger(self, *args, **kwargs):
        """Compute a trigger's characteristic function, with ObsPy's code.

        See `obspy.core.trace.Trace.trigger()` and, for the functions in
        Rust, `seis.pick.characteristic()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Trace
            A new trace of the characteristic function; this one is
            unchanged.
        """
        return _returned(self, _fallback(self, "trigger", args, kwargs))

    def newbyteorder(self, *args, **kwargs):
        """Convert the data to another byte order, with ObsPy's code.

        See `obspy.core.trace.Trace.newbyteorder()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Trace
            A new trace; this one is unchanged.
        """
        return _returned(self, _fallback(self, "newbyteorder", args, kwargs))

    def attach_response(self, inventories):
        """Attach the trace's response from an inventory as ``stats.response``.

        See `obspy.core.trace.Trace.attach_response()`.

        Parameters
        ----------
        inventories : obspy.Inventory, Network or list
            The station metadata to find the response in.

        Returns
        -------
        Trace
            A new trace with the response; this one is unchanged.

        Raises
        ------
        Exception
            If no response is found, as in ObsPy.
        """
        new = self.replace_stats(response=self._get_response(inventories))
        return _returned(self, new)

    def split(self):
        """Split the trace at its masked samples into contiguous traces.

        See `obspy.core.trace.Trace.split()`.

        Returns
        -------
        Stream
            New traces of the unmasked runs (views of this trace's data);
            this trace is unchanged.
        """
        if not np.ma.is_masked(self.data):
            return Stream([_derive(self, np.ma.getdata(self.data))])
        # (On a copy: ObsPy's split adds its processing entry to its input.)
        return _as_seis(obspy.Trace.split(self.copy()))

    def __mul__(self, num):
        return _as_seis(super().__mul__(num))

    def __truediv__(self, num):
        return _as_seis(super().__truediv__(num))

    def __mod__(self, num):
        return _as_seis(super().__mod__(num))


@cite(*OBSPY)
class Stream(obspy.Stream):
    """An immutable ObsPy `~~obspy.core.stream.Stream` whose processing runs in Rust.

    The methods process all traces at once, in parallel. A drop-in
    subclass: ``isinstance(st, obspy.Stream)`` holds and ObsPy's methods
    and arguments work. Unlike ObsPy, every method returns a new stream and
    leaves this one and its traces unchanged: the processing methods (see
    `Trace`), ``merge``, ObsPy's other methods that change traces
    (``resample``, ``rotate``, ``stack``, ...), and those that change the
    list of traces and return it (``append``, ``extend``, ``insert``,
    ``remove``, ``reverse``, ``sort``, ``clear``, ``cutout``, ``+=``).
    ``pop``, ``st[i] = tr`` and ``del st[i]`` raise ``TypeError``, as for a
    tuple. Traces' data is read-only and their stats immutable
    (`replace_stats()`).
    ``detrend``, ``taper``, ``filter``, ``differentiate``, ``integrate``,
    ``normalize``, ``trim``, ``merge``, ``remove_response`` and
    ``remove_sensitivity`` run in Rust and take ``legacy_obspy=False``:
    ``True`` runs ObsPy's own code, reproducing the ObsPy behaviours seis
    fixes (see the user guide); other options run ObsPy's code on a copy.

    Parameters
    ----------
    traces : obspy.Trace or list of obspy.Trace, optional
        The traces, as in ObsPy. Plain ObsPy traces are held as seis
        `Trace` views of them (`from_obspy()`: their data read-only, not
        copied; their stats immutable copies).

    Notes
    -----
    Calls from ObsPy's own code (``Stream`` methods seis does not
    override, ObsPy's signal processing helpers, plotting) still change
    the stream in place, as ObsPy expects, so that ObsPy keeps working on
    seis streams. Pass `to_obspy()` copies to other code that changes
    streams in place (e.g. SeisBench).

    See Also
    --------
    Trace : The traces' class.
    read : Read waveform files into a `Stream`.
    """

    def _new(self, traces):
        """A new stream of ``traces``, with copies of this one's other
        attributes."""
        new = object.__new__(type(self))
        for k, v in self.__dict__.items():
            if k != "traces":
                object.__setattr__(new, k, copy.deepcopy(v))
        new.traces = list(traces)
        return new

    @cite("virtanen2020")
    def detrend(self, type="simple", *, legacy_obspy=False, **options):
        """Remove a trend from every trace.

        ``"simple"``, ``"linear"`` (``bp`` breakpoints),
        ``"constant"``/``"demean"`` and ``"polynomial"`` (``order``) run in
        Rust; other types (e.g. ``"spline"``), other options and masked data
        run ObsPy's code. See `Trace.detrend()` and
        `obspy.core.stream.Stream.detrend()`.

        Parameters
        ----------
        type : str, default "simple"
            The method, as in ObsPy (case-insensitive): ``"simple"``
            subtracts the line through the first and last samples,
            ``"linear"`` a least-squares line, ``"constant"`` or
            ``"demean"`` the mean, ``"polynomial"`` a polynomial of order
            ``order``; ``"spline"`` runs ObsPy's code.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **options
            The method's options, as in ObsPy: ``bp`` (integer breakpoints,
            sample indices) for ``"linear"`` (``"constant"`` and ``"demean"``
            accept it but subtract one mean over the whole trace); an integer
            ``order`` for ``"polynomial"``
            (``plot=True`` runs ObsPy's code).

        Returns
        -------
        Stream
            A new detrended stream; this one is unchanged.
        """
        out = None if legacy_obspy else _detrend(self.traces, type, options)
        if out is None:
            return _returned(self, _fallback(self, "detrend", (type,), options))
        return _returned(self, self._new(out))

    @cite("virtanen2020")
    def taper(
        self,
        max_percentage,
        type="hann",
        max_length=None,
        side="both",
        *,
        legacy_obspy=False,
        **kwargs,
    ):
        """Taper the ends of every trace.

        The windows ``"cosine"``, ``"barthann"``, ``"bartlett"``,
        ``"blackman"``, ``"blackmanharris"``, ``"bohman"``, ``"boxcar"``,
        ``"flattop"``, ``"gaussian"``, ``"general_gaussian"``,
        ``"hamming"``, ``"hann"``, ``"kaiser"``, ``"nuttall"``,
        ``"parzen"`` and ``"triang"`` run in Rust; others (``"chebwin"``,
        ``"dpss"``) run ObsPy's code. See `Trace.taper()` and
        `obspy.core.stream.Stream.taper()`.

        Parameters
        ----------
        max_percentage : float or None
            Length of the taper at each end as a fraction of each trace (0 to
            0.5); ``None`` sets no limit by fraction.
        type : str, default "hann"
            The window, as in ObsPy (case-insensitive).
        max_length : float, optional
            Length of the taper at each end in s. With both limits the shorter
            taper is used; with neither the whole trace is tapered.
        side : str, default "both"
            Taper ``"both"`` ends, only the ``"left"`` or only the ``"right"``.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **kwargs
            The window's options, as in ObsPy: ``halfcosine`` and ``sactaper``
            for ``"cosine"``, ``std`` for ``"gaussian"``, ``p`` and ``sig`` for
            ``"general_gaussian"``, ``beta`` for ``"kaiser"``, and ``sym``.

        Returns
        -------
        Stream
            A new tapered stream; this one is unchanged.

        Raises
        ------
        ValueError
            If ``side`` is not ``"both"``, ``"left"`` or ``"right"``.

        Warns
        -----
        UserWarning
            If the requested taper is longer than a trace (it is shortened to
            the trace's length).
        """
        args = (max_percentage, type, max_length, side)
        out = None if legacy_obspy else _taper(self.traces, *args, kwargs)
        if out is None:
            return _returned(self, _fallback(self, "taper", args, kwargs))
        return _returned(self, self._new(out))

    @cite("virtanen2020")
    def filter(self, type, *args, legacy_obspy=False, **options):
        """Filter every trace.

        Butterworth ``bandpass``, ``bandstop``, ``lowpass`` and ``highpass``
        with keyword frequencies run in Rust; other filters (Chebyshev, FIR)
        and frequencies given positionally run ObsPy's code. See
        `Trace.filter()` and `obspy.core.stream.Stream.filter()`.

        Parameters
        ----------
        type : str
            The filter, as in ObsPy (case-insensitive), e.g. ``"bandpass"``.
        *args : float
            The filter frequencies (Hz) given positionally, as in ObsPy.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **options
            The filter's options, as in ObsPy: ``freq`` (Hz) for ``lowpass``
            and ``highpass``, ``freqmin`` and ``freqmax`` (Hz) for
            ``bandpass`` and ``bandstop``, ``corners`` (default 4) and
            ``zerophase`` (default False).

        Returns
        -------
        Stream
            A new filtered stream; this one is unchanged.

        Raises
        ------
        NotImplementedError
            If a trace has masked samples, as in ObsPy.

        Warns
        -----
        UserWarning
            If the high corner of a bandpass is at or above a trace's Nyquist
            frequency (a high-pass is applied instead), as in ObsPy.
        """
        out = None if legacy_obspy else _filter(self.traces, type, args, options)
        if out is None:
            return _returned(self, _fallback(self, "filter", (type, *args), options))
        return _returned(self, self._new(out))

    def differentiate(self, method="gradient", *, legacy_obspy=False):
        """Differentiate every trace with respect to time (``np.gradient``).

        ``"gradient"`` runs in Rust; masked data runs ObsPy's code. See
        `Trace.differentiate()` and `obspy.core.stream.Stream.differentiate()`.

        Parameters
        ----------
        method : str, default "gradient"
            The method, as in ObsPy (case-insensitive): ``"gradient"``,
            central differences inside and first differences at the ends.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).

        Returns
        -------
        Stream
            A new differentiated stream (data units per s); this one is unchanged.
        """
        out = None
        if not legacy_obspy:
            out = _calculus(self.traces, "differentiate", method, {})
        if out is None:
            return _returned(self, _fallback(self, "differentiate", (method,)))
        return _returned(self, self._new(out))

    @cite("virtanen2020")
    def integrate(self, method="cumtrapz", *, legacy_obspy=False, **options):
        """Integrate every trace with respect to time (cumulative trapezoid).

        ``"cumtrapz"`` runs in Rust; other methods (``"spline"``) and masked
        data run ObsPy's code. See `Trace.integrate()` and
        `obspy.core.stream.Stream.integrate()`.

        Parameters
        ----------
        method : str, default "cumtrapz"
            The method, as in ObsPy (case-insensitive): ``"cumtrapz"``, the
            trapezoidal rule starting from zero, or ``"spline"``.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **options
            Options of the method, as in ObsPy (e.g. the spline order ``k``
            for ``"spline"``).

        Returns
        -------
        Stream
            A new integrated stream (data units times s); this one is unchanged.
        """
        out = None
        if not legacy_obspy:
            out = _calculus(self.traces, "integrate", method, options)
        if out is None:
            return _returned(self, _fallback(self, "integrate", (method,), options))
        return _returned(self, self._new(out))

    def normalize(self, global_max=False, *, legacy_obspy=False):
        """Normalize every trace, by its own or the stream's largest absolute sample.

        Integer data becomes float64, as in ObsPy. See
        `obspy.core.stream.Stream.normalize()`.

        Parameters
        ----------
        global_max : bool, default False
            Divide every trace by the stream's largest absolute sample;
            otherwise each by its own. A zero divisor warns and leaves the
            data unchanged.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).

        Returns
        -------
        Stream
            A new normalized stream; this one is unchanged.

        Raises
        ------
        ValueError
            If a trace is empty, as in ObsPy.

        Warns
        -----
        UserWarning
            If the divisor is zero (the data is not changed), as in ObsPy.
        """
        if (
            legacy_obspy
            or not _supported(self.traces)
            or _masked_division(self.traces, None)
        ):
            return _returned(self, _fallback(self, "normalize", (global_max,)))
        if not global_max:
            return _returned(self, self._new(_normalize(self.traces, None)))
        if any(not len(tr.data) for tr in self.traces):
            raise ValueError(
                "zero-size array to reduction operation maximum which has no identity"
            )
        b = _Batch(self.traces, skip_empty=False)
        _, index = _rs.max_arrays(b.arrays, masks=b.masks)
        values = [
            abs(tr.data[int(k)]) for tr, k in zip(self.traces, index, strict=True)
        ]
        norm = max(values) if values else None
        if norm is not None and not norm:
            _emit(
                [
                    "Attempting to normalize by dividing through zero. This is not "
                    "allowed and the data will thus not be changed."
                ]
            )
            outs = [_derive(tr, tr.data) for tr in self.traces]
            info = _processing_info("normalize", norm=norm)
            for tr in outs:
                tr._internal_add_processing_info(info)
            return _returned(self, self._new(outs))
        out = _normalize(self.traces, None if norm is None else float(norm), norm)
        return _returned(self, self._new(out))

    def trim(
        self,
        starttime=None,
        endtime=None,
        pad=False,
        keep_empty_traces=False,
        nearest_sample=True,
        fill_value=None,
        *,
        legacy_obspy=False,
    ):
        """Cut every trace to ``starttime``-``endtime``.

        See `Trace.trim()` and `obspy.core.stream.Stream.trim()`: data that
        is one run of a trace's samples is a view of them. Bounds whose
        `obspy.UTCDateTime` precision is not the default 6 run ObsPy's code.

        Parameters
        ----------
        starttime : obspy.UTCDateTime, optional
            The new start; by default each trace's start. With
            ``nearest_sample=False`` a number is seconds after each trace's
            start.
        endtime : obspy.UTCDateTime, optional
            The new end; by default each trace's end. With
            ``nearest_sample=False`` a number is seconds before each trace's
            end.
        pad : bool, default False
            Allow bounds outside a trace, filling the samples there with
            ``fill_value``.
        keep_empty_traces : bool, default False
            Keep traces left without samples; by default they are dropped.
        nearest_sample : bool, default True
            Select the samples nearest the bounds, which are first moved onto
            the samples of the first trace, as in ObsPy; False selects the
            inner ones (the next sample after ``starttime``, the previous
            sample before ``endtime``).
        fill_value : int, float or None, default None
            Value of padded samples; ``None`` makes the data a masked array
            when samples are padded, as in ObsPy.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).

        Returns
        -------
        Stream
            A new trimmed stream; this one is unchanged.

        Raises
        ------
        TypeError
            If ``nearest_sample`` is True and a bound is neither an
            `obspy.UTCDateTime` nor None.
        ValueError
            If ``starttime`` is after ``endtime``.
        """
        if legacy_obspy or _odd_precision(starttime, endtime):
            args = (starttime, endtime, pad, keep_empty_traces, nearest_sample)
            return _returned(self, _fallback(self, "trim", (*args, fill_value)))
        if not self:
            return _returned(self, self._new([]))
        starttime, endtime = _stream_bounds(
            self, starttime, endtime, nearest_sample, "trim"
        )
        res = _trim(self.traces, starttime, endtime, pad, nearest_sample, fill_value)
        info = _processing_info(
            "trim",
            starttime,
            endtime,
            pad=pad,
            nearest_sample=nearest_sample,
            fill_value=fill_value,
        )
        outs = _apply_trim(self.traces, res, info)
        if not keep_empty_traces:
            outs = [tr for tr in outs if tr.stats.npts]
        return _returned(self, self._new(outs))

    def slice(
        self, starttime=None, endtime=None, keep_empty_traces=False, nearest_sample=True
    ):
        """Return a new stream of `Trace.slice()` views between two times.

        The new traces' data are views of this stream's (as in ObsPy); this
        stream is not changed. See `obspy.core.stream.Stream.slice()`.

        Parameters
        ----------
        starttime : obspy.UTCDateTime, optional
            The start of the slice; by default each trace's start. With
            ``nearest_sample=False`` a number is seconds after each trace's
            start.
        endtime : obspy.UTCDateTime, optional
            The end of the slice; by default each trace's end. With
            ``nearest_sample=False`` a number is seconds before each trace's
            end.
        keep_empty_traces : bool, default False
            Keep traces left without samples; by default they are dropped.
        nearest_sample : bool, default True
            Select the samples nearest the bounds, which are first moved onto
            the samples of the first trace, as in ObsPy; False selects the
            inner ones (the next sample after ``starttime``, the previous
            sample before ``endtime``).

        Returns
        -------
        Stream
            A new stream of new traces whose data are views of this stream's.

        Raises
        ------
        TypeError
            If ``nearest_sample`` is True and a bound is neither an
            `obspy.UTCDateTime` nor None.
        ValueError
            If ``starttime`` is after ``endtime``.
        """
        if not self:
            return self._new([])
        if _odd_precision(starttime, endtime):
            args = (starttime, endtime, keep_empty_traces, nearest_sample)
            return _fallback(self, "slice", args, result=True)
        starttime, endtime = _stream_bounds(
            self, starttime, endtime, nearest_sample, "slice"
        )
        res = _trim(self.traces, starttime, endtime, False, nearest_sample, None)
        info = _processing_info(
            "trim", starttime=starttime, endtime=endtime, nearest_sample=nearest_sample
        )
        outs = _apply_trim(self.traces, res, info)
        if not keep_empty_traces:
            outs = [tr for tr in outs if tr.stats.npts]
        return self._new(outs)

    def merge(
        self,
        method=0,
        fill_value=None,
        interpolation_samples=0,
        *,
        legacy_obspy=False,
        **kwargs,
    ):
        """Merge traces of the same id.

        Traces of the kernels' dtypes (float64, float32, int64, int32, int16)
        with a fill of ``None``, a number, ``"latest"`` or ``"interpolate"``
        merge in Rust; others run ObsPy's code. See
        `obspy.core.stream.Stream.merge()`.

        Parameters
        ----------
        method : int, default 0
            How overlaps are handled, as in ObsPy: ``0`` or ``1`` (see
            ObsPy's ``Trace.__add__``), or ``-1`` (only the clean-up of
            identical or adjacent traces every merge starts with).
        fill_value : int, float, str or None, default None
            Value of gap samples: a number, ``"latest"`` (the last sample
            before the gap), ``"interpolate"`` (linear), or ``None`` (a
            masked array where there are gaps), as in ObsPy. Not used for
            ``method=-1``.
        interpolation_samples : int, default 0
            Samples interpolated across overlaps with ``method=1`` (``-1``:
            all overlapping samples), as in ObsPy.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **kwargs
            ``misalignment_threshold`` (default 0.01): the fraction of a
            sample by which traces may be off each other's sampling grid and
            still merge, as in ObsPy.

        Returns
        -------
        Stream
            A new merged stream; this one is unchanged.

        Raises
        ------
        TypeError
            For any other keyword in ``**kwargs``.
        Exception
            If traces of one id differ in sampling rate, dtype or calibration
            factor, as in ObsPy (not checked for ``method=-1``).
        """
        args = (method, fill_value, interpolation_samples)
        merged = None
        if not legacy_obspy:
            merged = _merge(self, *args, kwargs)
        if merged is None:
            return _returned(self, _fallback(self, "merge", args, kwargs))
        outs = []
        for src, start, unchanged, data, mask in merged:
            if unchanged:
                # The trace's own samples (its start possibly moved onto the
                # sampling grid): shared, as they are read-only.
                data = src.data
            elif mask is not None:
                data = np.ma.MaskedArray(data, mask=mask)
            outs.append(_derive(src, data, starttime=UTCDateTime(ns=start)))
        return _returned(self, self._new(outs))

    def remove_response(
        self,
        inventory=None,
        output="VEL",
        water_level=60,
        pre_filt=None,
        zero_mean=True,
        taper=True,
        taper_fraction=0.05,
        plot=False,
        fig=None,
        *,
        legacy_obspy=False,
        **kwargs,
    ):
        """Deconvolve the instrument response of every trace.

        All traces are processed in one call in parallel, each distinct
        response evaluated once, in Rust; ``plot``, masked or complex data and
        parameter values seis does not handle run ObsPy's code. See
        `Trace.remove_response()` and
        `obspy.core.stream.Stream.remove_response()`.

        Parameters
        ----------
        inventory : obspy.Inventory, Network or list, optional
            The station metadata to find the responses in: an
            `obspy.Inventory` (an `seis.inventory.Inventory` too), a
            ``Network`` or a list of them; by default the response attached
            to each trace as ``stats.response``. It is not modified. Read a
            file with ``seis.read_inventory(path)`` first.
        output : str, default "VEL"
            The output, as in ObsPy: ``"DISP"`` (m), ``"VEL"`` (m/s),
            ``"ACC"`` (m/s²) or ``"DEF"`` (the response's own units). These
            units hold for motion sensors; for other inputs (e.g. pressure)
            ``"VEL"`` gives the response's own units as ``"DEF"`` does, and
            ``"DISP"`` and ``"ACC"`` raise ``ValueError``.
        water_level : float or None, default 60
            Water level of the inverse spectrum (dB); ``None`` for none.
        pre_filt : sequence of float, optional
            Corner frequencies ``(f1, f2, f3, f4)`` (Hz, ``f1 < f2 <= f3 <
            f4``) of a cosine taper applied in the frequency domain before
            deconvolution: one between ``f2`` and ``f3``, zero below ``f1``
            and above ``f4``. None or an empty sequence applies none.
        zero_mean : bool, default True
            Subtract each trace's mean before deconvolution.
        taper : bool, default True
            Apply a cosine taper in the time domain before deconvolution.
        taper_fraction : float, default 0.05
            Fraction of each trace the cosine taper spans (0 to 1).
        plot : bool or str, default False
            Plot the processing steps (or save the plot to this file name), as
            in ObsPy; runs ObsPy's code.
        fig : matplotlib.figure.Figure, optional
            The figure to plot into, as in ObsPy.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).
        **kwargs
            ``start_stage``, ``end_stage`` (int) and
            ``hide_sensitivity_mismatch_warning`` (bool), as in ObsPy's
            `obspy.core.inventory.response.Response.get_evalresp_response()`.

        Returns
        -------
        Stream
            A new stream in the ``output`` units; this one is unchanged.

        Raises
        ------
        ValueError
            If a trace has no response (one error names every such
            channel), or for an ``output`` other than the four above, a
            non-finite ``water_level``, a ``pre_filt`` that is not four
            finite frequencies in the order above, or, with ``taper=True``,
            a ``taper_fraction`` outside 0 to 1.
        TypeError
            For any other keyword in ``**kwargs``, a ``stats.response``
            that is not an ObsPy ``Response``, or a file name as
            ``inventory``.
        """
        from seis.waveform import _response

        _response.check_inventory(inventory)
        new = _response.run(
            self,
            "remove_response",
            self._new,
            not legacy_obspy and not plot,
            inventory,
            (
                output,
                water_level,
                pre_filt,
                zero_mean,
                taper,
                taper_fraction,
                plot,
                fig,
            ),
            kwargs,
        )
        return _returned(self, new)

    def remove_sensitivity(self, inventory=None, *, legacy_obspy=False):
        """Divide every trace by its overall instrument sensitivity.

        Masked or complex data and inventory arguments seis does not handle
        run ObsPy's code. See `Trace.remove_sensitivity()` and
        `obspy.core.stream.Stream.remove_sensitivity()`.

        Parameters
        ----------
        inventory : obspy.Inventory, Network or list, optional
            The station metadata to find the responses in: an
            `obspy.Inventory` (an `seis.inventory.Inventory` too), a
            ``Network`` or a list of them; by default the response attached
            to each trace as ``stats.response``. It is not modified. Read a
            file with ``seis.read_inventory(path)`` first.
        legacy_obspy : bool, default False
            Run ObsPy's own code, reproducing the ObsPy behaviours seis fixes
            (see the user guide).

        Returns
        -------
        Stream
            A new stream divided by the sensitivities; this one is unchanged.

        Raises
        ------
        ValueError
            If a trace has no response (one error names every such
            channel) or it has no instrument sensitivity.
        TypeError
            For a file name as ``inventory``.
        """
        from seis.waveform import _response

        _response.check_inventory(inventory)
        new = _response.run(
            self,
            "remove_sensitivity",
            self._new,
            not legacy_obspy,
            inventory,
        )
        return _returned(self, new)

    # ----------------------------------------------------------------------
    # construction, copies

    def __init__(self, traces=None):
        super().__init__(traces=traces)
        self.traces = [_as_trace(tr) for tr in self.traces]

    def copy(self):
        """Return a copy of the stream.

        The copy holds copies of the traces: their own stats, this
        stream's read-only data (no samples are copied). Use
        ``copy.deepcopy`` for a copy of the samples too.

        Returns
        -------
        Stream
            The copy.
        """
        new = self._new(tr.copy() for tr in self.traces)
        if _obspy_caller():
            for tr in new.traces:
                _thaw(tr)  # ObsPy's code copies to change the copy in place.
        return new

    def replace_stats(self, **changes):
        """Return a new stream whose traces have changed stats.

        Every trace gets the same changes (see `Trace.replace_stats()`);
        the data arrays are shared, not copied.

        Parameters
        ----------
        **changes
            The stats fields to set on every trace, e.g. ``network="XX"``.

        Returns
        -------
        Stream
            A new stream; this one is unchanged.

        Raises
        ------
        ValueError
            As `Trace.replace_stats()`.
        AttributeError
            As `Trace.replace_stats()`.
        """
        return self._new(tr.replace_stats(**changes) for tr in self.traces)

    def write(self, filename, format=None, **kwargs):
        """Write the stream to a file with ObsPy's writers.

        ObsPy's writer gets a copy with writable data: some writers change
        the stream they are given (GSE2 compresses the samples in place,
        SEG-Y adds headers to the stats). This stream is unchanged.

        Parameters
        ----------
        filename : str or file-like
            The file to write.
        format : str, optional
            The format, as in `obspy.core.stream.Stream.write()`.
        **kwargs
            The writer's options.

        Returns
        -------
        None
            Nothing; the file is written.
        """
        _fallback(self, "write", (filename, format), kwargs, result=True)

    def __setitem__(self, index, trace):
        # Immutable, as a tuple (ObsPy's own code still edits the list; a
        # plain ObsPy trace is then held as a seis view of it).
        if not _obspy_caller():
            raise TypeError(
                "seis streams are immutable: 'st[i] = trace' would change the "
                "stream; build a new one, e.g. wf.Stream([*st[:i], trace, "
                "*st[i + 1:]])"
            )
        if isinstance(index, slice):
            trace = [_as_trace(tr) for tr in trace]
        else:
            trace = _as_trace(trace)
        super().__setitem__(index, trace)

    def __delitem__(self, index):
        if not _obspy_caller():
            raise TypeError(
                "seis streams are immutable: 'del st[i]' would change the stream; "
                "select the traces to keep instead, e.g. st[:i] + st[i + 1:] or "
                "st.select(...)"
            )
        return super().__delitem__(index)

    def pop(self, index=-1):
        """Not supported: seis streams are immutable.

        Use ``st[i]`` for a trace and ``st[:i] + st[i + 1:]`` or
        ``st.select(...)`` for the others. ObsPy's own code calling it gets
        ObsPy's ``pop``.

        Parameters
        ----------
        index : int, default -1
            As in ObsPy.

        Returns
        -------
        Trace
            The trace removed, for ObsPy's own code only.

        Raises
        ------
        TypeError
            Always, outside ObsPy's code.
        """
        if not _obspy_caller():
            raise TypeError(
                "seis streams are immutable: pop() would change the stream; use "
                "st[i] for the trace and st[:i] + st[i + 1:] or st.select(...) "
                "for the others"
            )
        return super().pop(index)

    # ----------------------------------------------------------------------
    # ObsPy's methods that change the list of traces and return it

    def _listed(self, name, *args):
        """ObsPy's list method ``name`` on a new stream of these traces."""
        new = self._new(self.traces)
        getattr(obspy.Stream, name)(new, *args)
        new.traces = _copies(new.traces)
        return new

    def __iadd__(self, other):
        return _returned(self, self._listed("__iadd__", other), thaw=False)

    def __add__(self, other):
        return self._listed("__iadd__", other)

    def __getitem__(self, index):
        out = super().__getitem__(index)
        if isinstance(index, slice) and not _obspy_caller():
            return self._new(_copies(out.traces))
        return out

    def select(self, *args, **kwargs):
        """Return a new stream of the traces that match.

        The traces are copies (their own stats, the data shared,
        read-only). See `obspy.core.stream.Stream.select()`.

        Parameters
        ----------
        *args
            As in ObsPy.
        **kwargs
            As in ObsPy (``network``, ``station``, ``component``, ...).

        Returns
        -------
        Stream
            A new stream; this one is unchanged.
        """
        out = super().select(*args, **kwargs)
        if _obspy_caller():  # ObsPy's code may change the traces it selects.
            return out
        return self._new(_copies(out.traces))

    def __mul__(self, num):
        return _as_seis(super().__mul__(num))

    def append(self, trace):
        """Return a new stream with ``trace`` appended.

        See `obspy.core.stream.Stream.append()`.

        Parameters
        ----------
        trace : obspy.Trace
            The trace to append.

        Returns
        -------
        Stream
            A new stream; this one is unchanged.
        """
        return _returned(self, self._listed("append", trace), thaw=False)

    def extend(self, trace_list):
        """Return a new stream with the traces of ``trace_list`` appended.

        See `obspy.core.stream.Stream.extend()`.

        Parameters
        ----------
        trace_list : list of obspy.Trace or obspy.Stream
            The traces to append.

        Returns
        -------
        Stream
            A new stream; this one is unchanged.
        """
        return _returned(self, self._listed("extend", trace_list), thaw=False)

    def insert(self, position, object):
        """Return a new stream with a trace or traces inserted at ``position``.

        See `obspy.core.stream.Stream.insert()`.

        Parameters
        ----------
        position : int
            The index to insert at.
        object : obspy.Trace, list of obspy.Trace or obspy.Stream
            The traces to insert.

        Returns
        -------
        Stream
            A new stream; this one is unchanged.
        """
        return _returned(self, self._listed("insert", position, object), thaw=False)

    def remove(self, trace):
        """Return a new stream without the first trace equal to ``trace``.

        See `obspy.core.stream.Stream.remove()`.

        Parameters
        ----------
        trace : obspy.Trace
            The trace to leave out.

        Returns
        -------
        Stream
            A new stream; this one is unchanged.

        Raises
        ------
        ValueError
            If no trace equals ``trace``, as in ObsPy.
        """
        return _returned(self, self._listed("remove", trace), thaw=False)

    def reverse(self):
        """Return a new stream of the traces in reverse order.

        Returns
        -------
        Stream
            A new stream; this one is unchanged.
        """
        return _returned(self, self._listed("reverse"), thaw=False)

    def sort(
        self,
        keys=("network", "station", "location", "channel", "starttime", "endtime"),
        reverse=False,
    ):
        """Return a new stream of the traces sorted by ``keys``.

        See `obspy.core.stream.Stream.sort()`.

        Parameters
        ----------
        keys : sequence of str
            The stats keys to sort by, the first the most significant.
        reverse : bool, default False
            Sort in descending order.

        Returns
        -------
        Stream
            A new sorted stream; this one is unchanged.
        """
        return _returned(self, self._listed("sort", list(keys), reverse), thaw=False)

    def clear(self):
        """Return a new empty stream (a copy of this one without traces).

        Returns
        -------
        Stream
            A new stream; this one is unchanged.
        """
        return _returned(self, self._new([]), thaw=False)

    def cutout(self, starttime, endtime):
        """Return a new stream without the samples between two times.

        See `obspy.core.stream.Stream.cutout()`.

        Parameters
        ----------
        starttime : obspy.UTCDateTime
            The start of the samples to leave out.
        endtime : obspy.UTCDateTime
            The end of the samples to leave out.

        Returns
        -------
        Stream
            A new stream (data views of this one's); this one is unchanged.
        """
        return _returned(self, self._listed("cutout", starttime, endtime), thaw=False)

    # ----------------------------------------------------------------------
    # ObsPy's other methods that change traces, on a copy

    def resample(self, *args, **kwargs):
        """Resample every trace in the frequency domain, with ObsPy's code.

        See `obspy.core.stream.Stream.resample()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Stream
            A new resampled stream; this one is unchanged.
        """
        return _returned(self, _fallback(self, "resample", args, kwargs))

    def decimate(self, *args, **kwargs):
        """Downsample every trace by an integer factor, with ObsPy's code.

        See `obspy.core.stream.Stream.decimate()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Stream
            A new decimated stream; this one is unchanged.
        """
        return _returned(self, _fallback(self, "decimate", args, kwargs))

    def interpolate(self, *args, **kwargs):
        """Interpolate every trace to a new sampling rate, with ObsPy's code.

        See `obspy.core.stream.Stream.interpolate()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Stream
            A new interpolated stream; this one is unchanged.
        """
        return _returned(self, _fallback(self, "interpolate", args, kwargs))

    def simulate(self, *args, **kwargs):
        """Correct every trace for a response and simulate another (ObsPy's code).

        See `obspy.core.stream.Stream.simulate()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Stream
            A new stream with the simulated response; this one is unchanged.
        """
        return _returned(self, _fallback(self, "simulate", args, kwargs))

    def trigger(self, *args, **kwargs):
        """Compute a trigger's characteristic function of every trace (ObsPy's code).

        See `obspy.core.stream.Stream.trigger()` and, for the functions in
        Rust, `seis.pick.characteristic()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Stream
            A new stream of the characteristic functions; this one is
            unchanged.
        """
        return _returned(self, _fallback(self, "trigger", args, kwargs))

    def newbyteorder(self, *args, **kwargs):
        """Convert every trace's data to another byte order, with ObsPy's code.

        See `obspy.core.stream.Stream.newbyteorder()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Stream
            A new stream; this one is unchanged.
        """
        return _returned(self, _fallback(self, "newbyteorder", args, kwargs))

    def rotate(self, *args, **kwargs):
        """Rotate components, with ObsPy's code.

        See `obspy.core.stream.Stream.rotate()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Stream
            A new stream of the rotated components; this one is unchanged.
        """
        return _returned(self, _fallback(self, "rotate", args, kwargs))

    def stack(self, *args, **kwargs):
        """Stack traces by id, station or all together, with ObsPy's code.

        See `obspy.core.stream.Stream.stack()`.

        Parameters
        ----------
        *args
            Positional arguments of ObsPy's method.
        **kwargs
            Keyword arguments of ObsPy's method.

        Returns
        -------
        Stream
            A new stream of the stacks; this one is unchanged.
        """
        return _returned(self, _fallback(self, "stack", args, kwargs))

    def attach_response(self, inventories):
        """Attach every trace's response from an inventory as ``stats.response``.

        A trace without a response in ``inventories`` keeps none and warns,
        as in ObsPy. See `obspy.core.stream.Stream.attach_response()`.

        Parameters
        ----------
        inventories : obspy.Inventory, Network or list
            The station metadata to find the responses in.

        Returns
        -------
        Stream
            A new stream with the responses; this one is unchanged.
        """
        return _returned(self, _fallback(self, "attach_response", (inventories,)))

    def split(self):
        """Split every trace at its masked samples into contiguous traces.

        See `obspy.core.stream.Stream.split()`.

        Returns
        -------
        Stream
            A new stream of the unmasked runs (views of this stream's data);
            this one is unchanged.
        """
        return self._new(t for tr in self.traces for t in Trace.split(_as_trace(tr)))


@cite(*OBSPY)
def from_obspy(obj):
    """Convert an ObsPy trace or stream to a seis one without copying data.

    Parameters
    ----------
    obj : obspy.Trace or obspy.Stream
        The trace or stream, of any ObsPy class. It is not changed.

    Returns
    -------
    Trace or Stream
        A seis `Trace` or `Stream` whose data are read-only views of the
        data arrays of ``obj`` (no samples are copied) and whose stats are
        immutable copies of its stats.
        Changes made later to ``obj``'s arrays show through them.

    Raises
    ------
    TypeError
        If ``obj`` is neither an `obspy.Trace` nor an `obspy.Stream`.

    See Also
    --------
    to_obspy : The conversion back.
    """
    if isinstance(obj, obspy.Stream):
        return Stream(traces=[from_obspy(tr) for tr in obj])
    if isinstance(obj, obspy.Trace):
        return _view_as(obj, Trace, _read_only(obj.data))
    raise TypeError(f"expected an obspy Trace or Stream, not {type(obj).__name__}")


@cite(*OBSPY)
def to_obspy(obj):
    """Convert a seis trace or stream to a plain ObsPy one, with writable data.

    For code that changes traces in place, as ObsPy's own methods do (e.g.
    SeisBench). The cost is one copy of every sample.

    Parameters
    ----------
    obj : Trace or Stream
        The trace or stream (any `obspy.Trace` or `obspy.Stream` is taken).
        It is not changed.

    Returns
    -------
    obspy.Trace or obspy.Stream
        A plain `obspy.Trace` or `obspy.Stream` with writable copies of the
        data of ``obj`` and plain, editable ObsPy copies of its stats.

    Raises
    ------
    TypeError
        If ``obj`` is neither a trace nor a stream.

    See Also
    --------
    from_obspy : The conversion to seis.
    """
    if isinstance(obj, obspy.Stream):
        return obspy.Stream(traces=[to_obspy(tr) for tr in obj])
    if isinstance(obj, obspy.Trace):
        return _view_as(obj, obspy.Trace, obj.data.copy())
    raise TypeError(f"expected a Trace or Stream, not {type(obj).__name__}")


def _view_as(tr: obspy.Trace, cls: type[obspy.Trace], data: np.ndarray) -> obspy.Trace:
    """A new ``cls`` trace with ``data`` and copies of ``tr``'s stats
    (frozen for a seis trace, plain ObsPy ``Stats`` otherwise) and other
    attributes."""
    new = object.__new__(cls)
    seis = issubclass(cls, Trace)
    for k, v in tr.__dict__.items():
        if k == "data":
            v = data
        elif k == "stats":
            # (A copy of frozen stats is frozen.)
            v = _copy_stats(v)
            if not seis:
                v = _thaw_stats(v)
            elif type(v) is not _FrozenStats:
                v = _freeze_stats(v)
        else:
            v = copy.deepcopy(v)
        object.__setattr__(new, k, v)
    return new


def _copies(traces) -> list:
    """Copies of ``traces`` as seis traces: their own stats and other
    attributes, the data shared, read-only (so that editing the headers of
    a new stream leaves those of the one it came from)."""
    return [_view_as(tr, Trace, _read_only(tr.data)) for tr in traces]


def _as_trace(tr):
    """``tr`` as a seis `Trace`: itself, or a view of a plain ObsPy trace."""
    if isinstance(tr, obspy.Trace) and not isinstance(tr, Trace):
        return from_obspy(tr)
    return tr


@cite(*OBSPY)
def read(*args, **kwargs) -> Stream:
    """Read waveform files with `obspy.read()` into a seis `Stream`.

    The traces ObsPy read are kept as seis `Trace`, their data arrays
    read-only; no samples are copied.

    Parameters
    ----------
    *args
        Positional arguments of `obspy.read()`, e.g. a file name, URL, path
        or file-like object (wildcards allowed) and the format.
    **kwargs
        Keyword arguments of `obspy.read()` (``format``, ``headonly``,
        ``starttime``, ``endtime``, ``dtype``, ...) and of the format's
        reader.

    Returns
    -------
    Stream
        The traces read, as a seis `Stream` of `Trace`.

    Examples
    --------
    ```python
    import seis

    st = seis.read()  # ObsPy's example stream
    st = st.filter("bandpass", freqmin=1.0, freqmax=10.0)
    ```
    """
    st = obspy.read(*args, **kwargs)
    for tr in st:
        _own(tr)
    out = Stream.__new__(Stream)
    out.__dict__.update(st.__dict__)
    return out
