"""The aggregated warnings of instrument responses."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np

from seis.warnings import ResponseWarning

__all__ = ["every", "warn", "warn_diagnostics"]


def every(ids: Sequence[str]) -> str:
    """``ids`` (in order, each once), as one name or a count and every name:
    an error names every channel that lacks a response."""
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
        "changed": (
            "Another response begins before the record ends, and the one at its "
            "start was used to its end (cut the record there first, with "
            "select(time=...))"
        ),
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
