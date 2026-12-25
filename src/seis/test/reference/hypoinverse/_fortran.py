"""Helpers for fixed-column Fortran records."""

from __future__ import annotations

import math


def implied(value: float | None, width: int, decimals: int) -> str:
    """
    Format a number as a Fortran Fw.d field without a decimal point (the
    decimals are implied), right-justified. None or NaN gives blanks.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return " " * width
    text = str(round(value * 10**decimals))
    if len(text) > width:
        raise ValueError(f"{value} does not fit in {width} columns")
    return text.rjust(width)
