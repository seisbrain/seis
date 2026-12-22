"""Packages seis works without, with errors that say how to install them."""

from __future__ import annotations


def import_obspy():
    """The module `obspy`, or an ImportError that names the extra."""
    try:
        import obspy
    except ImportError as e:
        raise ImportError(
            "this conversion needs ObsPy: pip install 'seis[obspy]'"
        ) from e
    return obspy
