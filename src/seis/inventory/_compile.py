"""ObsPy responses as the columns of `seis._seis.response`, the
lookup of each channel's response."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from obspy import Inventory  # (first, as every module does: see the threads test)
from obspy.core.inventory import (
    CoefficientsTypeResponseStage,
    FIRResponseStage,
    Network,
    PolesZerosResponseStage,
    PolynomialResponseStage,
    Response,
    ResponseListResponseStage,
)

from seis.inventory._diagnostics import every

__all__ = [
    "compile_any",
    "compile_responses",
    "inventories",
    "resolve",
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
# finding each channel's response
# --------------------------------------------------------------------------


def inventories(inventory: Any) -> list:
    """The inventories and networks of the argument ``inventory``: one, or a
    list of them. ``TypeError`` for anything else."""
    if isinstance(inventory, str | bytes | os.PathLike):
        raise TypeError(
            f"inventory: {inventory!r} is a path: read it first with "
            "seis.read_inventory(path)"
        )
    if isinstance(inventory, Inventory | Network):
        return [inventory]
    items = list(inventory) if isinstance(inventory, Iterable) else [inventory]
    for item in items:
        if not isinstance(item, Inventory | Network):
            raise TypeError(
                f"inventory: {type(item).__name__} is neither an inventory nor a "
                "network, of seis's or ObsPy's"
            )
    return items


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


def _finder(inv: Any, wanted: set, channels: Sequence[Any]):
    """``find(i, key, t)``: the responses of ``inv`` matching channel ``i``
    (SEED id ``key``, start ``t``) in order (a lazy seis inventory looks
    them up in its document)."""
    from seis.inventory._inventory import Inventory as Lazy
    from seis.inventory._inventory import _view

    view = _view(inv) if isinstance(inv, Lazy) else None
    if view is not None:
        return view.finder(channels)
    index = _index(inv, wanted)

    def find(i: int, key: tuple, t: Any) -> list:
        return [
            r
            for start, end, r in index.get(key, ())
            if (start is None or start <= t) and (end is None or end >= t)
        ]

    return find


def resolve(
    channels: Sequence[Any], inventories: Sequence[Any]
) -> tuple[list, list, list[str]]:
    """The response of each channel (its ``id`` and ``start``) as ObsPy's
    ``Trace._get_response`` finds it: the distinct ``Response`` objects, the
    index of each channel's, and the ids of channels with several matches (the
    first wins). ``ValueError`` names every channel without one (at the start
    of its first record)."""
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

    keys = [tuple(one.id.split(".")) for one in channels]
    wanted = {k for k in keys if len(k) == 4}
    finders = [_finder(inv, wanted, channels) for inv in inventories]
    missing: dict[str, Any] = {}
    for i, (one, key) in enumerate(zip(channels, keys, strict=True)):
        matches = [r for find in finders for r in find(i, key, one.start)]
        if not matches:
            missing.setdefault(one.id, one.start)
            continue
        if len(matches) > 1:
            several.append(one.id)
        add(matches[0])
    if missing:
        raise ValueError(
            "No matching response information found for "
            + every([f"{k} at {t}" for k, t in missing.items()])
            + "."
            + (
                ""
                if len(missing) == 1
                else " Leave out the channels without one first: keep those "
                "that inventory.select(...) finds at their start with a "
                "response."
            )
        )
    return responses, which, several
