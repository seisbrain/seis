"""
TauP's model files: ``.nd`` (named discontinuities) and ``.tvel``.

Both list points of a whole planet from its surface (depth 0) to its
centre, velocities linear between points, a repeated depth a
discontinuity. The readers return a TauP profile, which every
`seis.taup` function takes as its ``velocity_model``: an `xarray.Dataset`
on the dim ``point`` with the coordinate ``depth`` (m), ``vp`` and ``vs``
(m/s), and ``density`` (kg/m³), ``qp`` and ``qs`` when the file has them,
and attrs ``name`` (the file's name up to its first dot, or ``"seis"``)
and, for the discontinuities an ``.nd`` file names, ``moho``, ``cmb`` and
``iocb`` (m). A profile of your own is the same Dataset; its deepest point
is the planet's centre, so its depth is the radius.
`seis.io.read_velocity_model()` reads the same files as layered models
for the location programs (formats ``taup.nd`` and ``taup.tvel``).
"""

from __future__ import annotations

from pathlib import Path

import xarray as xr

from seis._seis import taup as _taup
from seis.io._source import open_source
from seis.taup.core import PROFILE_DIM

_UNITS = {"depth": "m", "vp": "m/s", "vs": "m/s", "density": "kg/m3"}


def _name(source) -> str:
    """The model's name: the file's name up to its first dot, else "seis"."""
    if source.name.startswith("<"):
        return "seis"
    return Path(source.name).name.split(".")[0] or "seis"


def _profile(points: dict, name: str) -> xr.Dataset:
    """The profile Dataset of the binding's points, its arrays read-only."""
    for k in ("depth", "vp", "vs", "density", "qp", "qs"):
        if k in points:
            points[k].flags.writeable = False
    data = {}
    for k in ("vp", "vs", "density", "qp", "qs"):
        if k in points:
            attrs = {"units": _UNITS[k]} if k in _UNITS else {}
            data[k] = (PROFILE_DIM, points[k], attrs)
    attrs: dict[str, object] = {"name": name}
    named = ("moho", "cmb", "iocb")
    attrs.update({k: points[k] for k in named if points[k] is not None})
    depth = (PROFILE_DIM, points["depth"], {"units": "m"})
    return xr.Dataset(data, coords={"depth": depth}, attrs=attrs)


def read_nd(path=None, *, text: str | None = None) -> xr.Dataset:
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
    xarray.Dataset
        The profile (see `seis.taup.io`): ``depth`` (m), ``vp``, ``vs``
        (m/s) and the other columns on the dim ``point``; attrs ``name`` and
        the named discontinuities' depths (m).

    Raises
    ------
    ValueError
        If the text is not a valid ``.nd`` model.
    """
    src = open_source(path, text=text)
    return _profile(_taup.parse_nd(src.text()), _name(src))


def read_tvel(path=None, *, text: str | None = None) -> xr.Dataset:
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
    xarray.Dataset
        The profile (see `seis.taup.io`): ``depth`` (m), ``vp``, ``vs``
        (m/s) and ``density`` (kg/m³, when the file has it) on the dim
        ``point``; attr ``name``.

    Raises
    ------
    ValueError
        If the text is not a valid ``.tvel`` model.
    """
    src = open_source(path, text=text)
    return _profile(_taup.parse_tvel(src.text()), _name(src))


__all__ = ["read_nd", "read_tvel"]
