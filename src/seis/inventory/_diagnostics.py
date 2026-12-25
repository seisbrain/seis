"""The aggregated warnings of instrument responses."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from seis.core import _warn
from seis.warnings import ResponseWarning

__all__ = ["every", "warn", "warn_diagnostics"]


def every(ids: Sequence[str]) -> str:
    """``ids`` (in order, each once), as one name or a count and every name:
    an error names every channel that lacks a response."""
    ids = list(dict.fromkeys(ids))
    if len(ids) == 1:
        return ids[0]
    return f"{len(ids)} channels ({', '.join(ids)})"


def warn(kind: str, items: Sequence[str]) -> None:
    """One `ResponseWarning` of ``kind`` about ``items``, if any: channels, or
    changes of response (``"changed"``), each a channel and a time."""
    noun = "change(s) of response" if kind == "changed" else "channel(s)"
    text = {
        "several": "with more than one matching response; using the first",
        "changed": (
            "during a record: the response at its start was used to its end (cut the "
            "record there first, with select(time=...))"
        ),
        "list": (
            "with a response list stage extrapolated beyond its frequencies; "
            "consider adjusting 'pre_filt' and/or 'water_level'"
        ),
        "polynomial": (
            "with a polynomial stage whose DC offset is ignored in frequency domain "
            "calculations"
        ),
        "mismatch": (
            "whose computed and reported sensitivities differ by more than 5 percent"
        ),
    }[kind]
    _warn.warn_events(ResponseWarning, text, items, noun=noun)


def warn_diagnostics(res: dict, ids: Sequence[str], hide_mismatch: bool) -> None:
    """The warnings of the diagnostics of the bindings' result ``res``
    (one entry per id), as `warn()`."""
    keys = {
        "list": "list_extrapolated",
        "polynomial": "polynomial_offset",
        "mismatch": "sensitivity_mismatch",
    }
    for kind, key in keys.items():
        if kind != "mismatch" or not hide_mismatch:
            warn(kind, [ids[int(i)] for i in np.flatnonzero(res[key])])
