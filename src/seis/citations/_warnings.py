"""The warning of `seis.citations.scan`."""

from __future__ import annotations

from seis.core import warnings as aw


class ScanWarning(aw.SeisWarning):
    """Files or notebook cells `seis.citations.scan()` could not parse
    (a syntax error) and left out."""
