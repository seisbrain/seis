"""ObsPy responses as the columns of `seis._seis.response`, the
lookup of each trace's response, and the aggregated warnings."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from obspy.core.inventory import (
    CoefficientsTypeResponseStage,
    FIRResponseStage,
    Inventory,
    Network,
    PolesZerosResponseStage,
    PolynomialResponseStage,
    Response,
    ResponseListResponseStage,
)

from seis.core import warnings as aw

__all__ = [
    "ResponseWarning",
    "compile_any",
    "compile_responses",
    "resolve",
    "warn",
    "warn_diagnostics",
]

# Stage kinds of the ``kind`` column (``codes`` in
# crates/seis-response/src/model.rs).
_GAIN = 0
_PZ = {"LAPLACE (RADIANS/SECOND)": 1, "LAPLACE (HERTZ)": 2, "DIGITAL (Z-TRANSFORM)": 3}
_PZ_DIGITAL = 3
_CF = {"ANALOG (RADIANS/SECOND)": 4, "ANALOG (HERTZ)": 5, "DIGITAL": 6}
_FIR = {"NONE": 7, "ODD": 8, "EVEN": 9}
_LIST = 10
_POLYNOMIAL = 11

_DECIMATION = (
    "decimation_correction",
    "decimation_delay",
    "decimation_factor",
    "decimation_input_sample_rate",
    "decimation_offset",
)


class ResponseWarning(aw.SeisWarning):
    """A condition of instrument responses worth knowing about (several
    matching responses, extrapolated response lists, polynomial offsets,
    sensitivities that differ from the stages), issued once per kind and
    call with the ids concerned."""


def _floats(values: Iterable[Any]) -> list[float]:
    return [float(v) for v in values]


def _sampling_rate(response: Response, stage: Any) -> float:
    """The input rate ObsPy gives a poles-and-zeros stage without a
    decimation (``Response._call_eval_resp_for_frequencies``)."""
    sr = response.get_sampling_rates()
    seq = stage.stage_sequence_number
    if sr and seq in sr and sr[seq]["input_sampling_rate"]:
        return float(sr[seq]["input_sampling_rate"])
    return 1.0


def _stage_columns(response: Response, stage: Any, cols: dict) -> None:
    """Append one stage to ``cols`` (see `compile_responses()`)."""
    coefficients: list[float] = []
    denominators: list[float] = []
    zeros: list[complex] = []
    poles: list[complex] = []
    lf: list[float] = []
    la: list[float] = []
    lp: list[float] = []
    a0 = nf = math.nan
    rate = correction = math.nan
    if isinstance(stage, PolesZerosResponseStage):
        kind = _PZ.get(stage.pz_transfer_function_type)
        if kind is None:
            raise ValueError(
                f"unknown transfer function type {stage.pz_transfer_function_type!r}"
            )
        a0 = float(stage.normalization_factor)
        nf = float(stage.normalization_frequency)
        zeros = [complex(z) for z in stage.zeros]
        poles = [complex(p) for p in stage.poles]
    elif isinstance(stage, CoefficientsTypeResponseStage):
        kind = _CF.get(stage.cf_transfer_function_type)
        if kind is None:
            raise ValueError(
                f"unknown transfer function type {stage.cf_transfer_function_type!r}"
            )
        coefficients = _floats(stage.numerator)
        denominators = _floats(stage.denominator)
    elif isinstance(stage, ResponseListResponseStage):
        kind = _LIST
        for e in stage.response_list_elements:
            lf.append(float(e.frequency))
            la.append(float(e.amplitude))
            lp.append(float(e.phase))
    elif isinstance(stage, FIRResponseStage):
        kind = _FIR.get(stage.symmetry)
        if kind is None:
            raise ValueError(f"unknown FIR symmetry {stage.symmetry!r}")
        coefficients = _floats(stage.coefficients)
    elif isinstance(stage, PolynomialResponseStage):
        kind = _POLYNOMIAL
        coefficients = _floats(stage.coefficients)
    else:
        kind = _GAIN
    values = [getattr(stage, k) for k in _DECIMATION]
    if None not in values:
        rate = float(stage.decimation_input_sample_rate)
        correction = float(stage.decimation_correction)
    elif kind in _PZ.values() and stage.stage_gain:
        # ObsPy fills a missing or partial decimation of a poles-and-zeros
        # stage with a gain (only a digital one needs its rate).
        correction = 0.0
        if kind == _PZ_DIGITAL:
            rate = _sampling_rate(response, stage)
    elif any(v is not None for v in values):
        raise ValueError("If a decimation is given, all values must be specified.")
    has_gain = stage.stage_gain is not None and stage.stage_gain_frequency is not None
    units = stage.input_units
    if not units and stage.stage_sequence_number == 1:
        # ObsPy takes the overall input units for a first stage without.
        sens = response.instrument_sensitivity
        units = sens.input_units if sens is not None else None
    cols["kind"].append(kind)
    cols["sequence"].append(int(stage.stage_sequence_number))
    cols["gain"].append(float(stage.stage_gain) if has_gain else math.nan)
    cols["gain_frequency"].append(
        float(stage.stage_gain_frequency) if has_gain else math.nan
    )
    cols["a0"].append(a0)
    cols["normalization_frequency"].append(nf)
    cols["input_rate"].append(rate)
    cols["correction"].append(correction)
    cols["input_units"].append(units or None)
    for name, part in (
        ("coefficients", coefficients),
        ("denominators", denominators),
        ("zeros", zeros),
        ("poles", poles),
        ("list_frequency", lf),
        ("list_amplitude", la),
        ("list_phase", lp),
    ):
        cols[name].extend(part)
    for offs, name in (
        ("coefficient_offsets", "coefficients"),
        ("denominator_offsets", "denominators"),
        ("zero_offsets", "zeros"),
        ("pole_offsets", "poles"),
        ("list_offsets", "list_frequency"),
    ):
        cols[offs].append(len(cols[name]))


def compile_responses(
    responses: Sequence[Response],
    names: Sequence[str] | None = None,
    start_stage: int | None = None,
    end_stage: int | None = None,
) -> dict:
    """The columns `seis._seis.response` reads for ``responses``
    (ObsPy ``Response`` objects, not modified), with the stages from
    ``start_stage`` to ``end_stage`` (as ObsPy, which ignores the others).
    ``names`` name the responses in error messages."""
    cols: dict[str, list] = {
        k: []
        for k in (
            "sensitivity",
            "sensitivity_frequency",
            "kind",
            "sequence",
            "gain",
            "gain_frequency",
            "a0",
            "normalization_frequency",
            "input_rate",
            "correction",
            "input_units",
            "coefficients",
            "denominators",
            "zeros",
            "poles",
            "list_frequency",
            "list_amplitude",
            "list_phase",
        )
    }
    for k in (
        "response_offsets",
        "coefficient_offsets",
        "denominator_offsets",
        "zero_offsets",
        "pole_offsets",
        "list_offsets",
    ):
        cols[k] = [0]
    for i, r in enumerate(responses):
        try:
            sens = r.instrument_sensitivity
            value = None if sens is None else sens.value
            cols["sensitivity"].append(math.nan if value is None else float(value))
            cols["sensitivity_frequency"].append(
                float(sens.frequency) if sens is not None and sens.frequency else 0.0
            )
            for stage in r.response_stages:
                seq = stage.stage_sequence_number
                if (start_stage is None or seq >= start_stage) and (
                    end_stage is None or seq <= end_stage
                ):
                    _stage_columns(r, stage, cols)
        except (TypeError, ValueError) as e:
            name = names[i] if names is not None else f"response {i}"
            raise ValueError(f"{name}: {e}") from None
        cols["response_offsets"].append(len(cols["kind"]))
    out: dict[str, Any] = {}
    for k, v in cols.items():
        if k == "input_units":
            out[k] = v
        elif k in ("zeros", "poles"):
            out[k] = np.array(v, dtype=np.complex128)
        elif k in ("kind", "sequence") or k.endswith("offsets"):
            out[k] = np.array(v, dtype=np.int64)
        else:
            out[k] = np.array(v, dtype=np.float64)
    return out


# Offsets columns and the column each indexes.
_OFFSETS = {
    "response_offsets": "kind",
    "coefficient_offsets": "coefficients",
    "denominator_offsets": "denominators",
    "zero_offsets": "zeros",
    "pole_offsets": "poles",
    "list_offsets": "list_frequency",
}


def _concat(parts: list[dict]) -> dict:
    """The columns of several `compile_responses()` results, in order."""
    out: dict[str, Any] = {}
    for k in parts[0]:
        if k == "input_units":
            out[k] = [u for p in parts for u in p[k]]
        elif k in _OFFSETS:
            pieces, base = [parts[0][k][:1]], 0
            for p in parts:
                pieces.append(p[k][1:] + base)
                base += len(p[_OFFSETS[k]])
            out[k] = np.concatenate(pieces)
        else:
            out[k] = np.concatenate([p[k] for p in parts])
    return out


def compile_any(
    responses: Sequence[Any],
    names: Sequence[str],
    start_stage: int | None = None,
    end_stage: int | None = None,
) -> dict:
    """`compile_responses()` of ObsPy ``Response`` objects and of
    responses of seis's lazy inventories (compiled from the document)."""
    from seis.inventory._inventory import RustResponse

    runs: list[tuple[Any, list, list]] = []
    for r, name in zip(responses, names, strict=True):
        source = r.source if isinstance(r, RustResponse) else None
        if not runs or runs[-1][0] is not source:
            runs.append((source, [], []))
        runs[-1][1].append(r)
        runs[-1][2].append(name)
    parts = [
        compile_responses(items, labels, start_stage, end_stage)
        if source is None
        else source.doc.response_columns(
            np.array([r.index for r in items], dtype=np.int64), start_stage, end_stage
        )
        for source, items, labels in runs
    ]
    if len(parts) == 1:
        return parts[0]
    return _concat(parts)


# --------------------------------------------------------------------------
# finding each trace's response
# --------------------------------------------------------------------------


class Unrecognised(Exception):
    """An ``inventory`` argument seis does not handle (ObsPy's code runs)."""


def _inventories(inventory: Any) -> list:
    if isinstance(inventory, Inventory | Network):
        return [inventory]
    try:
        items = list(inventory)
    except TypeError:
        raise Unrecognised from None
    out = []
    for item in items:
        if isinstance(item, Inventory | Network):
            out.append(item)
        elif hasattr(item, "get_response"):
            raise Unrecognised
        # ObsPy skips anything else (its get_response fails).
    return out


def _index(inv: Any, wanted: set) -> dict:
    """``{(net, sta, loc, cha): [(start, end, response), ...]}`` of an
    inventory or network in order, for the wanted ids."""
    nets = {k[0] for k in wanted}
    index: dict[tuple, list] = {}
    for net in [inv] if isinstance(inv, Network) else inv.networks:
        if net.code not in nets:
            continue
        for sta in net.stations:
            for cha in sta.channels:
                key = (net.code, sta.code, cha.location_code, cha.code)
                if key in wanted and cha.response is not None:
                    index.setdefault(key, []).append(
                        (cha.start_date, cha.end_date, cha.response)
                    )
    return index


def _finder(inv: Any, wanted: set, traces: Sequence[Any]):
    """``find(i, key, t)``: the responses of ``inv`` matching trace ``i``
    (SEED id ``key``, start ``t``) in order (a lazy seis inventory looks
    them up in its document)."""
    from seis.inventory._inventory import Inventory as Lazy
    from seis.inventory._inventory import _view

    view = _view(inv) if isinstance(inv, Lazy) else None
    if view is not None:
        return view.finder(list(traces))
    index = _index(inv, wanted)

    def find(i: int, key: tuple, t: Any) -> list:
        return [
            r
            for start, end, r in index.get(key, ())
            if (start is None or start <= t) and (end is None or end >= t)
        ]

    return find


def resolve(traces: Sequence[Any], inventory: Any) -> tuple[list, list, list[str]]:
    """Each trace's response as ObsPy's ``Trace._get_response`` finds it:
    the distinct ``Response`` objects, the index of each trace's, and the
    ids of traces with several matches (the first wins). ``ValueError``
    names every channel without one (at its first trace's start);
    ``TypeError`` for an attached ``stats.response`` of another type;
    `Unrecognised` for an inventory argument seis does not handle."""
    responses: list = []
    seen: dict[int, int] = {}
    which: list[int] = []
    several: list[str] = []

    def add(r: Response) -> None:
        k = seen.get(id(r))
        if k is None:
            k = seen[id(r)] = len(responses)
            responses.append(r)
        which.append(k)

    if inventory is None:
        missing = [tr.id for tr in traces if "response" not in tr.stats]
        if missing:
            raise ValueError(
                f"{_every(missing)}: No response information found. Use "
                "`inventory` parameter to specify an inventory with response "
                "information."
            )
        for tr in traces:
            r = tr.stats.response
            if not isinstance(r, Response):
                raise TypeError(
                    "Response attached to Trace.stats must be of type "
                    "obspy.core.inventory.response.Response "
                    f"(but is of type {type(r)})."
                )
            add(r)
        return responses, which, several
    keys = [tuple(tr.id.split(".")) for tr in traces]
    wanted = {k for k in keys if len(k) == 4}
    finders = [_finder(inv, wanted, traces) for inv in _inventories(inventory)]
    missing: dict[str, Any] = {}
    for i, (tr, key) in enumerate(zip(traces, keys, strict=True)):
        t = tr.stats.starttime
        matches = [r for find in finders for r in find(i, key, t)]
        if not matches:
            missing.setdefault(tr.id, t)
            continue
        if len(matches) > 1:
            several.append(tr.id)
        add(matches[0])
    if missing:
        raise ValueError(
            "No matching response information found for "
            + _every([f"{k} at {t}" for k, t in missing.items()])
            + "."
            + (
                ""
                if len(missing) == 1
                else " Leave out the traces without one first: keep those "
                "whose channel inventory.select(...) finds at their start "
                "with a response."
            )
        )
    return responses, which, several


def _every(ids: Sequence[str]) -> str:
    """``ids`` (in order, each once), as one name or a count and every name:
    an error names every trace that lacks a response."""
    ids = list(dict.fromkeys(ids))
    if len(ids) == 1:
        return ids[0]
    return f"{len(ids)} channels ({', '.join(ids)})"


def _listing(ids: Sequence[str]) -> str:
    ids = list(dict.fromkeys(ids))
    if len(ids) > 10:
        return ", ".join(ids[:10]) + f" and {len(ids) - 10} more"
    return ", ".join(ids)


def warn(kind: str, ids: Sequence[str], stacklevel: int) -> None:
    """One `ResponseWarning` of ``kind`` for ``ids`` (none for no
    ids), attributed ``stacklevel`` frames above the caller (1: the
    caller itself)."""
    if not len(ids):
        return
    text = {
        "several": "Found more than one matching response; using the first",
        "list": (
            "A response list stage is extrapolated beyond its frequencies; "
            "consider adjusting 'pre_filt' and/or 'water_level'"
        ),
        "polynomial": (
            "A polynomial stage has a DC offset, which is ignored in frequency "
            "domain calculations"
        ),
        "mismatch": (
            "The computed and reported sensitivities differ by more than 5 percent"
        ),
        "gain": "A polynomial stage has no gain; using 1.0",
    }[kind]
    warnings.warn(
        f"{text}: {_listing(ids)}.", ResponseWarning, stacklevel=stacklevel + 1
    )


def warn_diagnostics(
    res: dict, ids: Sequence[str], hide_mismatch: bool, stacklevel: int
) -> None:
    """The warnings of the diagnostics of the bindings' result ``res``
    (one entry per id), as `warn()`."""
    keys = {
        "list": "list_extrapolated",
        "polynomial": "polynomial_offset",
        "mismatch": "sensitivity_mismatch",
    }
    for kind, key in keys.items():
        if kind != "mismatch" or not hide_mismatch:
            flagged = [ids[int(i)] for i in np.flatnonzero(res[key])]
            warn(kind, flagged, stacklevel + 1)
