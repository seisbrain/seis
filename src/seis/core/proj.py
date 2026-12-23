"""
Map projections shared by the programs.

`Projection` maps latitude and longitude (degrees) to a rectangular
frame in metres and back: x east and y north, or with a rotation r the
axes turned r counter-clockwise, so that north lies r clockwise from y
(``SIMPLE 0 0 30``: y points to azimuth 330, x to 60). NonLinLoc's
``TRANS NONE`` (the identity) takes the degrees as its km, so x is 1000
times the longitude. One class serves every program:

- NonLinLoc's ``TRANS`` transforms, with NonLinLoc's ellipsoid table:
  ``Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 35 -118 0")``, also
  ``NONE``, ``SIMPLE``, ``SDC``, ``LAMBERT`` and ``TRANS_MERC``, or a
  ``TRANSFORM`` line of a grid header;
- GrowClust3D's PROJ projections, with PROJ's ellipsoids:
  ``Projection.from_proj("tmerc", "WGS84", 35, -118)``, also ``aeqd``,
  ``merc`` and ``lcc``.

The two ellipsoid tables differ (NonLinLoc's ``WGS-84`` has 1/f = 298.254,
PROJ's 298.257223563), so a projection remembers the table its ellipsoid
came from, and projections compare equal only when every parameter is
equal. ``to_string()`` gives a lossless text form that
``Projection.from_string`` reads back exactly; grids store it in their
``projection`` attribute. ``to_xy`` and ``to_latlon`` take arrays or scalars
and run in Rust without copying 1-D float64 arrays.
"""

from __future__ import annotations

import math

import numpy as np

from seis._seis.common import Projection

__all__ = ["Projection", "as_projection"]

#: Kind names of the lossless text form (``Projection.to_string()``).
_KINDS = frozenset(
    ("identity", "simple", "sdc", "aeqd_sphere", "aeqd", "tmerc", "merc", "lcc")
)


def as_projection(projection) -> Projection | None:
    """
    A `Projection` from one, from text, or None.

    Parameters
    ----------
    projection : Projection, str or None
        A `Projection` or None, returned as they are, or text: either the
        lossless form of ``Projection.to_string()`` or NonLinLoc ``TRANS``
        arguments or a ``TRANSFORM`` line.

    Returns
    -------
    Projection or None
        The projection, or None when ``projection`` is None.

    Raises
    ------
    ValueError
        If ``projection`` is neither a `Projection`, text nor None, or the text
        is not a projection.
    """
    if projection is None or isinstance(projection, Projection):
        return projection
    if not isinstance(projection, str):
        raise ValueError(
            f"a projection is a Projection or its text, not {type(projection).__name__}"
        )
    words = projection.split()
    if words and words[0] in _KINDS:
        return Projection.from_string(projection)
    return Projection.from_trans(projection)


def _centre_projection(lat: np.ndarray, lon: np.ndarray) -> Projection:
    """
    Azimuthal equidistant projection around the mean position; the mean
    longitude is circular, so networks across the antimeridian work.
    """
    rad = np.radians(lon)
    centre = math.degrees(math.atan2(np.sin(rad).mean(), np.cos(rad).mean()))
    return Projection.from_trans(
        f"AZIMUTHAL_EQUIDIST WGS-84 {float(lat.mean())!r} {centre!r} 0.0"
    )
