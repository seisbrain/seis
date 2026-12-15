"""Rust-backed ``Trace`` and ``Stream``: the gathering of trace arrays, the
calls into :mod:`aseis._aseis.waveform` and the building of results."""

from __future__ import annotations

import copy
import inspect
import math
import sys
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import obspy
from obspy import UTCDateTime
from obspy.core import compatibility
from obspy.core.util.base import create_empty_data_chunk

from aseis._aseis import waveform as _rs

__all__ = ["Stream", "Trace", "from_obspy", "read", "to_obspy"]

# dtypes the kernels read without a copy (native byte order).
_KERNEL_DTYPES = frozenset(np.dtype(t) for t in ("f8", "f4", "i8", "i4", "i2"))
_WORDS = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
_ATOMIC = frozenset((str, int, float, bool, type(None)))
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


def _trace_class(tr: obspy.Trace) -> type[Trace]:
    return type(tr) if isinstance(tr, Trace) else Trace


def _derive(
    tr: obspy.Trace, data: np.ndarray, starttime: UTCDateTime | None = None
) -> Trace:
    """A new aseis trace with a copy of ``tr``'s stats and ``data`` (not
    copied)."""
    cls = _trace_class(tr)
    new = cls.__new__(cls)
    stats = _copy_stats(tr.stats)
    if starttime is not None:
        stats.starttime = starttime
    object.__setattr__(new, "stats", stats)
    for k, v in tr.__dict__.items():
        if k not in ("stats", "data"):
            object.__setattr__(new, k, copy.deepcopy(v))
    new.data = data
    return new


def _copy_stats(stats: obspy.core.trace.Stats) -> obspy.core.trace.Stats:
    """``copy.deepcopy(stats)``, four times faster for the usual stats:
    strings and numbers are shared (they cannot change in place), times
    and lists of strings copied directly, anything else deep-copied. One
    memo keeps values shared between fields (or referring back to the
    stats) shared in the copy, as ``deepcopy`` does."""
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
        elif t is list and all(type(x) in _ATOMIC for x in v):
            c = list(v)
        else:
            c = copy.deepcopy(v, memo)
        memo[id(v)] = d[k] = c
    return new


def _wrap(arr: np.ndarray, mask: np.ndarray | None, masked: bool) -> np.ndarray:
    if not masked:
        return arr
    return np.ma.MaskedArray(arr, mask=np.ma.nomask if mask is None else mask.copy())


def _emit(messages: Sequence[str]) -> None:
    for msg in dict.fromkeys(messages):
        warnings.warn(msg, UserWarning, stacklevel=4)


def _obspy_caller() -> bool:
    """Whether the method calling this was called from ObsPy's own code.

    ObsPy's code (``Stream`` methods aseis does not override, signal
    processing helpers, clients, plotting) calls ``trim``, ``filter``,
    ``detrend`` and the others for their effect in place; those calls get
    ``inplace=True`` so that ObsPy keeps working on aseis objects.
    """
    name = sys._getframe(2).f_globals.get("__name__", "")
    return name == "obspy" or name.startswith("obspy.")


def _supported(traces: Sequence[obspy.Trace], masked: bool = True) -> bool:
    """Whether the kernels take every trace: float64, float32, int64,
    int32 or int16 data in native byte order, and (``masked=False``) no
    masked arrays. Otherwise ObsPy's code runs."""
    return all(
        tr.data.dtype in _KERNEL_DTYPES
        and (masked or not isinstance(tr.data, np.ma.MaskedArray))
        for tr in traces
    )


def _fallback(obj: Any, name: str, inplace: bool, *args: Any, **kwargs: Any) -> Any:
    """Run ObsPy's own method on ``obj`` (``inplace``) or on a copy.

    The traces are plain ObsPy traces during the call, so ObsPy's code
    runs all the way down; traces ObsPy creates come back as aseis
    traces."""
    target = obj if inplace else obj.copy()
    is_stream = isinstance(target, obspy.Stream)
    traces = list(target) if is_stream else [target]
    classes = {id(tr): type(tr) for tr in traces}
    try:
        for tr in traces:
            tr.__class__ = obspy.Trace
        base = obspy.Stream if is_stream else obspy.Trace
        out = getattr(base, name)(target, *args, **kwargs)
    finally:
        for tr in traces:
            tr.__class__ = classes[id(tr)]
    out = target if out is None else out
    for tr in out if is_stream else [out]:
        if id(tr) not in classes:
            tr.__class__ = Trace
    return out


def _odd_precision(*times: Any) -> bool:
    """Whether a time bound has a ``UTCDateTime.precision`` other than the
    default 6 (ObsPy then rounds differences and comparisons to it; aseis's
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
        inplace: bool,
        info: str,
        keep_mask: bool,
        unchanged: Sequence[bool] | None = None,
    ) -> list[obspy.Trace]:
        """Attach the kernel outputs: in place, or as new traces."""
        if _debug_addresses is not None:
            _debug_addresses.extend(result.get("_input_addresses", []))
        outs: list[obspy.Trace] = list(self.traces)
        processed = set(self.index)
        if not inplace:
            for i, tr in enumerate(self.traces):
                if i not in processed:
                    outs[i] = _derive(tr, tr.data.copy())
        for k, i in enumerate(self.index):
            tr = self.traces[i]
            arr = result["arrays"][k]
            mask, masked = (
                (self.masks[k], self.masked[k]) if keep_mask else (None, False)
            )
            if unchanged is not None and unchanged[k]:
                # Left as it was (ObsPy returns before converting the data).
                target = tr if inplace else _derive(tr, tr.data.copy())
            elif inplace:
                if arr is not None:
                    tr.data = _wrap(arr, mask, masked)
                target = tr
            else:
                target = _derive(tr, _wrap(arr, mask, masked))
            target._internal_add_processing_info(info)
            outs[i] = target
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


def _detrend(traces, inplace, type, options):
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
        inplace=inplace,
        _debug_input_addresses=_debug_addresses is not None,
    )
    info = _processing_info("detrend", type=type, **options)
    return b.finish(res, inplace, info, keep_mask=False)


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


def _taper(traces, inplace, max_percentage, type, max_length, side, kwargs):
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
        inplace=inplace,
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
    return b.finish(res, inplace, info, keep_mask=True)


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


def _filter(traces, inplace, type, args, options):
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
        inplace=inplace,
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
    return b.finish(res, inplace, info, keep_mask=False)


def _calculus(traces, inplace, name, method, options):
    # Masked arrays: ObsPy's results (masks spreading in differentiate,
    # masked samples integrated as numbers) come from its code.
    if not _supported(traces, masked=False):
        return None
    ok = (
        method.lower() == "gradient" and not options
        if name == "differentiate"
        else method.lower() == "cumtrapz"
    )
    if not ok:
        return None
    b = _Batch(traces, skip_empty=True)
    res = _rs.calculus_arrays(
        b.arrays,
        b.stat("delta"),
        name,
        inplace=inplace,
        _debug_input_addresses=_debug_addresses is not None,
    )
    info = _processing_info(name, method=method, **options)
    return b.finish(res, inplace, info, keep_mask=False)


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


def _normalize(traces, inplace, norm, info_norm=None):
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
        inplace=inplace,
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
    return b.finish(res, inplace, info, keep_mask=True, unchanged=skipped)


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
    copy_data: bool,
) -> list[tuple[UTCDateTime, np.ndarray]]:
    """New start times and data of the trimmed traces (``Trace.trim``
    without the bookkeeping). ``copy_data`` copies every output; otherwise
    data that is one run of input samples is a view, as in ObsPy."""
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
        elif len(pieces) == 1 and pieces[0][0] == 0 and not copy_data:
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


def _apply_trim(traces, inplace, results, info):
    outs = []
    for tr, (start, data) in zip(traces, results, strict=True):
        if inplace:
            tr.stats.starttime = start
            tr.data = data
            target = tr
        else:
            target = _derive(tr, data, starttime=start)
        target._internal_add_processing_info(info)
        outs.append(target)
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


class Trace(obspy.Trace):
    """An ObsPy :class:`~obspy.core.trace.Trace` whose processing methods
    run in Rust.

    A drop-in subclass: ``isinstance(tr, obspy.Trace)`` holds and every
    method not listed here is ObsPy's. ``detrend``, ``taper``, ``filter``,
    ``differentiate``, ``integrate``, ``normalize`` and ``trim`` take
    ObsPy's arguments plus two keywords (``remove_response`` and
    ``remove_sensitivity`` too):

    - ``inplace=False``: unlike ObsPy, the trace is left unchanged and a
      new trace is returned (its data is a new array). ``inplace=True``
      modifies the trace and returns it; float64 data is then processed in
      its own memory without a copy.
    - ``legacy_obspy=False``: ``True`` runs ObsPy's own code, reproducing
      the ObsPy behaviours aseis fixes (see the user guide).

    Options not implemented in Rust (e.g. ``detrend("spline")``,
    Chebyshev or FIR filters, ``chebwin`` and ``dpss`` tapers) run ObsPy's
    code, on a copy unless ``inplace=True``.
    """

    def detrend(self, type="simple", *, inplace=False, legacy_obspy=False, **options):
        """Remove a trend: ``"simple"``, ``"linear"`` (``bp`` breakpoints),
        ``"constant"``/``"demean"`` or ``"polynomial"`` (``order``); see
        :meth:`obspy.core.trace.Trace.detrend`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _detrend([self], inplace, type, options)
            if out is not None:
                return out[0]
        return _fallback(self, "detrend", inplace, type, **options)

    def taper(
        self,
        max_percentage,
        type="hann",
        max_length=None,
        side="both",
        *,
        inplace=False,
        legacy_obspy=False,
        **kwargs,
    ):
        """Taper the ends; see :meth:`obspy.core.trace.Trace.taper`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _taper(
                [self], inplace, max_percentage, type, max_length, side, kwargs
            )
            if out is not None:
                return out[0]
        return _fallback(
            self, "taper", inplace, max_percentage, type, max_length, side, **kwargs
        )

    def filter(self, type, *args, inplace=False, legacy_obspy=False, **options):
        """Filter; Butterworth ``bandpass``, ``bandstop``, ``lowpass`` and
        ``highpass`` run in Rust; see :meth:`obspy.core.trace.Trace.filter`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _filter([self], inplace, type, args, options)
            if out is not None:
                return out[0]
        return _fallback(self, "filter", inplace, type, *args, **options)

    def differentiate(
        self, method="gradient", *, inplace=False, legacy_obspy=False, **options
    ):
        """Differentiate (``np.gradient``); see
        :meth:`obspy.core.trace.Trace.differentiate`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _calculus([self], inplace, "differentiate", method, options)
            if out is not None:
                return out[0]
        return _fallback(self, "differentiate", inplace, method, **options)

    def integrate(
        self, method="cumtrapz", *, inplace=False, legacy_obspy=False, **options
    ):
        """Integrate (cumulative trapezoid); see
        :meth:`obspy.core.trace.Trace.integrate`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _calculus([self], inplace, "integrate", method, options)
            if out is not None:
                return out[0]
        return _fallback(self, "integrate", inplace, method, **options)

    def normalize(self, norm=None, *, inplace=False, legacy_obspy=False):
        """Divide by ``|norm|`` or by the largest absolute sample; see
        :meth:`obspy.core.trace.Trace.normalize`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            if norm is not None and _number(norm) and not norm:
                # ObsPy warns and returns before touching the data.
                out = self if inplace else _derive(self, self.data.copy())
                _emit(
                    [
                        "Attempting to normalize by dividing through zero. This is "
                        "not allowed and the data will thus not be changed."
                    ]
                )
                out._internal_add_processing_info(
                    _processing_info("normalize", norm=norm)
                )
                return out
            res = _normalize([self], inplace, norm)
            if res is not None:
                return res[0]
        return _fallback(self, "normalize", inplace, norm)

    def trim(
        self,
        starttime=None,
        endtime=None,
        pad=False,
        nearest_sample=True,
        fill_value=None,
        *,
        inplace=False,
        legacy_obspy=False,
    ):
        """Cut to ``starttime``-``endtime``; see
        :meth:`obspy.core.trace.Trace.trim`. With ``inplace=False`` the
        result's data is a new array."""
        inplace = inplace or _obspy_caller()
        if legacy_obspy or _odd_precision(starttime, endtime):
            return _fallback(
                self,
                "trim",
                inplace,
                starttime,
                endtime,
                pad,
                nearest_sample,
                fill_value,
            )
        res = _trim(
            [self], starttime, endtime, pad, nearest_sample, fill_value, not inplace
        )
        info = _processing_info(
            "trim", starttime, endtime, pad, nearest_sample, fill_value
        )
        return _apply_trim([self], inplace, res, info)[0]

    def slice(self, starttime=None, endtime=None, nearest_sample=True):
        """A new trace from ``starttime`` to ``endtime`` whose data is a
        view of this trace's (as in ObsPy); see
        :meth:`obspy.core.trace.Trace.slice`."""
        if _odd_precision(starttime, endtime):
            return _fallback(self, "slice", True, starttime, endtime, nearest_sample)
        res = _trim([self], starttime, endtime, False, nearest_sample, None, False)
        info = _processing_info(
            "trim", starttime=starttime, endtime=endtime, nearest_sample=nearest_sample
        )
        return _apply_trim([self], False, res, info)[0]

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
        inplace=False,
        legacy_obspy=False,
        **kwargs,
    ):
        """Deconvolve the instrument response; see
        :meth:`obspy.core.trace.Trace.remove_response`. ``inventory`` is an
        ObsPy ``Inventory``, ``Network``, a list of them, a StationXML file
        name or ``None`` (``stats.response``); it is not modified."""
        from aseis.waveform import _response

        inplace = inplace or _obspy_caller()
        if not legacy_obspy and not plot:
            out = _response.remove_response(
                [self],
                inplace,
                inventory,
                output,
                water_level,
                pre_filt,
                zero_mean,
                taper,
                taper_fraction,
                plot,
                fig,
                kwargs,
            )
            if out is not None:
                return out[0]
        return _response.guarded(
            self,
            inventory,
            lambda: _fallback(
                self,
                "remove_response",
                inplace,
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
            ),
        )

    def remove_sensitivity(self, inventory=None, *, inplace=False, legacy_obspy=False):
        """Divide by the overall instrument sensitivity; see
        :meth:`obspy.core.trace.Trace.remove_sensitivity`. The inventory is
        not modified."""
        from aseis.waveform import _response

        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _response.remove_sensitivity([self], inplace, inventory)
            if out is not None:
                return out[0]
        return _response.guarded(
            self,
            inventory,
            lambda: _fallback(self, "remove_sensitivity", inplace, inventory),
        )


class Stream(obspy.Stream):
    """An ObsPy :class:`~obspy.core.stream.Stream` whose processing methods
    run in Rust, over all traces at once in parallel.

    A drop-in subclass: every method not listed here is ObsPy's. The
    processing methods take ObsPy's arguments plus ``inplace=False`` and
    ``legacy_obspy=False`` (see :class:`Trace`); by default they return a
    new stream and leave this one unchanged. Traces of any ObsPy class are
    processed; results are :class:`Trace`.
    """

    def _done(self, traces, inplace):
        if inplace:
            self.traces = list(traces)
            return self
        new = copy.copy(self)
        new.traces = list(traces)
        return new

    def detrend(self, type="simple", *, inplace=False, legacy_obspy=False, **options):
        """Remove a trend from every trace; see :meth:`Trace.detrend`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _detrend(self.traces, inplace, type, options)
            if out is not None:
                return self._done(out, inplace)
        return _fallback(self, "detrend", inplace, type, **options)

    def taper(
        self,
        max_percentage,
        type="hann",
        max_length=None,
        side="both",
        *,
        inplace=False,
        legacy_obspy=False,
        **kwargs,
    ):
        """Taper every trace; see :meth:`Trace.taper`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _taper(
                self.traces, inplace, max_percentage, type, max_length, side, kwargs
            )
            if out is not None:
                return self._done(out, inplace)
        return _fallback(
            self, "taper", inplace, max_percentage, type, max_length, side, **kwargs
        )

    def filter(self, type, *args, inplace=False, legacy_obspy=False, **options):
        """Filter every trace; see :meth:`Trace.filter`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _filter(self.traces, inplace, type, args, options)
            if out is not None:
                return self._done(out, inplace)
        return _fallback(self, "filter", inplace, type, *args, **options)

    def differentiate(self, method="gradient", *, inplace=False, legacy_obspy=False):
        """Differentiate every trace; see :meth:`Trace.differentiate`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _calculus(self.traces, inplace, "differentiate", method, {})
            if out is not None:
                return self._done(out, inplace)
        return _fallback(self, "differentiate", inplace, method)

    def integrate(
        self, method="cumtrapz", *, inplace=False, legacy_obspy=False, **options
    ):
        """Integrate every trace; see :meth:`Trace.integrate`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _calculus(self.traces, inplace, "integrate", method, options)
            if out is not None:
                return self._done(out, inplace)
        return _fallback(self, "integrate", inplace, method, **options)

    def normalize(self, global_max=False, *, inplace=False, legacy_obspy=False):
        """Normalize every trace, by its own or (``global_max``) the
        stream's largest absolute sample; see
        :meth:`obspy.core.stream.Stream.normalize`."""
        inplace = inplace or _obspy_caller()
        if (
            legacy_obspy
            or not _supported(self.traces)
            or _masked_division(self.traces, None)
        ):
            return _fallback(self, "normalize", inplace, global_max)
        if not global_max:
            return self._done(_normalize(self.traces, inplace, None), inplace)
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
            outs = [
                tr if inplace else _derive(tr, tr.data.copy()) for tr in self.traces
            ]
            info = _processing_info("normalize", norm=norm)
            for tr in outs:
                tr._internal_add_processing_info(info)
            return self._done(outs, inplace)
        out = _normalize(
            self.traces, inplace, None if norm is None else float(norm), norm
        )
        return self._done(out, inplace)

    def trim(
        self,
        starttime=None,
        endtime=None,
        pad=False,
        keep_empty_traces=False,
        nearest_sample=True,
        fill_value=None,
        *,
        inplace=False,
        legacy_obspy=False,
    ):
        """Cut every trace; see :meth:`obspy.core.stream.Stream.trim`."""
        inplace = inplace or _obspy_caller()
        if legacy_obspy or _odd_precision(starttime, endtime):
            return _fallback(
                self,
                "trim",
                inplace,
                starttime,
                endtime,
                pad,
                keep_empty_traces,
                nearest_sample,
                fill_value,
            )
        if not self:
            return self._done([], inplace)
        starttime, endtime = _stream_bounds(
            self, starttime, endtime, nearest_sample, "trim"
        )
        res = _trim(
            self.traces,
            starttime,
            endtime,
            pad,
            nearest_sample,
            fill_value,
            not inplace,
        )
        info = _processing_info(
            "trim",
            starttime,
            endtime,
            pad=pad,
            nearest_sample=nearest_sample,
            fill_value=fill_value,
        )
        outs = _apply_trim(self.traces, inplace, res, info)
        if not keep_empty_traces:
            outs = [tr for tr in outs if tr.stats.npts]
        return self._done(outs, inplace)

    def slice(
        self, starttime=None, endtime=None, keep_empty_traces=False, nearest_sample=True
    ):
        """A new stream of :meth:`Trace.slice` views; see
        :meth:`obspy.core.stream.Stream.slice`."""
        if not self:
            return copy.copy(self)
        if _odd_precision(starttime, endtime):
            return _fallback(
                self,
                "slice",
                True,
                starttime,
                endtime,
                keep_empty_traces,
                nearest_sample,
            )
        starttime, endtime = _stream_bounds(
            self, starttime, endtime, nearest_sample, "slice"
        )
        res = _trim(self.traces, starttime, endtime, False, nearest_sample, None, False)
        info = _processing_info(
            "trim", starttime=starttime, endtime=endtime, nearest_sample=nearest_sample
        )
        outs = _apply_trim(self.traces, False, res, info)
        if not keep_empty_traces:
            outs = [tr for tr in outs if tr.stats.npts]
        return self._done(outs, False)

    def merge(
        self,
        method=0,
        fill_value=None,
        interpolation_samples=0,
        *,
        inplace=False,
        legacy_obspy=False,
        **kwargs,
    ):
        """Merge traces of the same id; see
        :meth:`obspy.core.stream.Stream.merge`."""
        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            merged = _merge(self, method, fill_value, interpolation_samples, kwargs)
            if merged is not None:
                outs = []
                for src, start, unchanged, data, mask in merged:
                    data = data if mask is None else np.ma.MaskedArray(data, mask=mask)
                    start = UTCDateTime(ns=start)
                    if inplace and unchanged:
                        # Possibly moved onto the sampling grid.
                        src.stats.starttime = start
                        outs.append(src)
                    else:
                        outs.append(_derive(src, data, starttime=start))
                return self._done(outs, inplace)
        return _fallback(
            self, "merge", inplace, method, fill_value, interpolation_samples, **kwargs
        )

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
        inplace=False,
        legacy_obspy=False,
        **kwargs,
    ):
        """Deconvolve the instrument response of every trace, all in one
        call in parallel, each distinct response evaluated once; see
        :meth:`Trace.remove_response`."""
        from aseis.waveform import _response

        inplace = inplace or _obspy_caller()
        if not legacy_obspy and not plot:
            out = _response.remove_response(
                self.traces,
                inplace,
                inventory,
                output,
                water_level,
                pre_filt,
                zero_mean,
                taper,
                taper_fraction,
                plot,
                fig,
                kwargs,
            )
            if out is not None:
                return self._done(out, inplace)
        return _response.guarded(
            self,
            inventory,
            lambda: _fallback(
                self,
                "remove_response",
                inplace,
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
            ),
        )

    def remove_sensitivity(self, inventory=None, *, inplace=False, legacy_obspy=False):
        """Divide every trace by its overall instrument sensitivity; see
        :meth:`Trace.remove_sensitivity`."""
        from aseis.waveform import _response

        inplace = inplace or _obspy_caller()
        if not legacy_obspy:
            out = _response.remove_sensitivity(self.traces, inplace, inventory)
            if out is not None:
                return self._done(out, inplace)
        return _response.guarded(
            self,
            inventory,
            lambda: _fallback(self, "remove_sensitivity", inplace, inventory),
        )


def from_obspy(obj):
    """An aseis :class:`Trace` or :class:`Stream` from an ObsPy one,
    sharing its data arrays (no data is copied; stats are copied)."""
    if isinstance(obj, obspy.Stream):
        return Stream(traces=[from_obspy(tr) for tr in obj])
    if isinstance(obj, obspy.Trace):
        return _view_as(obj, Trace)
    raise TypeError(f"expected an obspy Trace or Stream, not {type(obj).__name__}")


def to_obspy(obj):
    """A plain ObsPy ``Trace`` or ``Stream`` sharing the data arrays of an
    aseis one (no data is copied; stats are copied)."""
    if isinstance(obj, obspy.Stream):
        return obspy.Stream(traces=[to_obspy(tr) for tr in obj])
    if isinstance(obj, obspy.Trace):
        return _view_as(obj, obspy.Trace)
    raise TypeError(f"expected a Trace or Stream, not {type(obj).__name__}")


def _view_as(tr: obspy.Trace, cls: type[obspy.Trace]) -> obspy.Trace:
    new = object.__new__(cls)
    for k, v in tr.__dict__.items():
        object.__setattr__(new, k, v if k == "data" else copy.deepcopy(v))
    return new


def read(*args, **kwargs) -> Stream:
    """:func:`obspy.read` returning an aseis :class:`Stream` of
    :class:`Trace` (the traces ObsPy read, with their data arrays, are
    kept; nothing is copied)."""
    st = obspy.read(*args, **kwargs)
    for tr in st:
        tr.__class__ = Trace
    out = Stream.__new__(Stream)
    out.__dict__.update(st.__dict__)
    return out
