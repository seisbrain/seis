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


def read_field(line: str, start: int, end: int, decimals: int = 0) -> float:
    """
    Read columns start..end (1-based, inclusive) as a Fortran Fw.d number.
    Blank fields give NaN; fields without a decimal point use the implied
    decimals.
    """
    text = line[start - 1 : end].strip()
    if not text:
        return math.nan
    try:
        if "." in text:
            return float(text)
        return int(text) / 10**decimals
    except ValueError:
        return math.nan


def read_text(line: str, start: int, end: int) -> str:
    """Return columns start..end (1-based, inclusive) stripped of blanks."""
    return line[start - 1 : end].strip()
