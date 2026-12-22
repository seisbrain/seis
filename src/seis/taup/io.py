"""
TauP's model files: ``.nd`` (named discontinuities) and ``.tvel``.

Both list points of a whole planet from its surface (depth 0) to its
centre, velocities linear between points, a repeated depth a
discontinuity. The readers return a TauP profile, which every
`seis.taup` function takes as its ``velocity_model``: a `pandas.DataFrame`
with a row for each point and the columns ``depth`` (m), ``vp`` and ``vs``
(m/s), ``density`` (kg/m³), ``qp`` and ``qs`` when the file has them, and
``discontinuity``, the name of the discontinuity at the point's depth
(``moho``, ``cmb`` or ``iocb``, on the first point of that depth) where the
file names one, else empty; ``attrs["name"]`` is the file's name up to its
first dot, or ``"seis"``. A profile of your own is such a table: its column
``discontinuity``, which may be all empty, tells it from a layered model
(`seis.core.velocity.layered_model()`), and its deepest point is the
planet's centre, so its depth is the radius.
`seis.io.read_velocity_model()` reads the same files as layered models
for the location programs (formats ``taup.nd`` and ``taup.tvel``).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from seis._seis import taup as _taup
from seis.io._source import open_source
from seis.taup.core import _DISCONTINUITIES


def _name(source) -> str:
    """The model's name: the file's name up to its first dot, else "seis"."""
    if source.name.startswith("<"):
        return "seis"
    return Path(source.name).name.split(".")[0] or "seis"


def _profile(points: dict, name: str) -> pd.DataFrame:
    """The profile table of the binding's points."""
    columns = ("depth", "vp", "vs", "density", "qp", "qs")
    profile = pd.DataFrame({k: points[k] for k in columns if k in points})
    names = [""] * len(profile)
    depths = points["depth"].tolist()
    for k in _DISCONTINUITIES:
        if points[k] is not None:
            first = depths.index(points[k])
            names[first] = f"{names[first]} {k}".strip()
    profile["discontinuity"] = pd.Series(names, dtype="str")
    profile.attrs["name"] = name
    return profile


def read_nd(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read a TauP ``.nd`` model file as written.

    Lines hold depth (km), P and S velocity (km/s) and, optionally, density
    (g/cm³) and the P and S quality factors; a line ``mantle`` (or ``moho``),
    ``outer-core`` (``cmb``) or ``inner-core`` (``iocb``) names the
    discontinuity at the depth of the point above it; ``#`` starts a
    comment. Values are converted to SI units.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        The profile (see `seis.taup.io`), a row for each point: ``depth``
        (m), ``vp``, ``vs`` (m/s), the file's other columns and
        ``discontinuity``.

    Raises
    ------
    ValueError
        If the text is not a valid ``.nd`` model.
    """
    src = open_source(path, text=text)
    return _profile(_taup.parse_nd(src.text()), _name(src))


def read_tvel(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read a TauP ``.tvel`` model file as written.

    The first two lines are a header (skipped); then lines hold depth (km),
    P and S velocity (km/s) and, optionally, density (g/cm³); ``#`` starts
    a comment. Values are converted to SI units.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        The profile (see `seis.taup.io`), a row for each point: ``depth``
        (m), ``vp``, ``vs`` (m/s), ``density`` (kg/m³, when the file has it)
        and ``discontinuity``, which is empty.

    Raises
    ------
    ValueError
        If the text is not a valid ``.tvel`` model.
    """
    src = open_source(path, text=text)
    return _profile(_taup.parse_tvel(src.text()), _name(src))


__all__ = ["read_nd", "read_tvel"]
