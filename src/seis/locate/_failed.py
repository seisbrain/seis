"""The events that a location program did not locate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis.core import _warn
from seis.core import tables as T
from seis.warnings import LocationFailedWarning


def not_located(
    program: str, title: str, ids: np.ndarray, failed: dict[int, str]
) -> pd.DataFrame:
    """The ``events`` rows of the ``program`` with a comment (it begins with its
    ``title``) that says why each of the ``failed`` (row of ``ids``: reason) was
    not located, with one warning."""
    rows, reasons = sorted(failed), [failed[e] for e in sorted(failed)]
    _warn.warn_events(
        LocationFailedWarning,
        "not located (the events' comments say why)",
        [f"{ids[e]} ({reason})" for e, reason in zip(rows, reasons, strict=True)],
    )
    return T.new_rows(
        "events",
        program,
        event_id=ids[rows],
        comments=[(f"{title}: not located ({reason})",) for reason in reasons],
    )


__all__ = ["not_located"]
