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


def import_pyplot():
    """The module `matplotlib.pyplot`, or an ImportError that names the extra."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("seis.viz needs matplotlib: pip install 'seis[viz]'") from e
    return plt
