"""
PyOcto (Münchmeyer, 2024) phase association computed by the Rust port.
:func:`associate` groups the P and S picks of a pick table into events,
returned as event tables (:class:`aseis.core.EventTables`, which
:func:`aseis.core.to_obspy` makes an ObsPy catalog), ready to be located
(:func:`aseis.hypoinverse.locate`, :func:`aseis.nonlinloc.locate`) or
relocated; :func:`associate_arrays` and
:func:`associate_tables` work on arrays and on PyOcto's DataFrames, with the
settings and their defaults in :data:`DEFAULTS`. :class:`OctoAssociator`
and the model classes take PyOcto's arguments, so PyOcto scripts only need
``import aseis.pyocto as pyocto``.
"""

from aseis.pyocto._warnings import (
    MissingStationWarning,
    PickSkippedWarning,
    PyOctoWarning,
)
from aseis.pyocto.compat import OctoAssociator
from aseis.pyocto.core import (
    DEFAULTS,
    associate,
    associate_arrays,
    associate_tables,
    resolve_model,
    station_projection,
)
from aseis.pyocto.models import (
    StationSpecificVelocityModel1D,
    TravelTimeModel,
    TravelTimeTable,
    VelocityModel0D,
    VelocityModel1D,
    travel_time_table,
)

__all__ = [
    "DEFAULTS",
    "MissingStationWarning",
    "OctoAssociator",
    "PickSkippedWarning",
    "PyOctoWarning",
    "StationSpecificVelocityModel1D",
    "TravelTimeModel",
    "TravelTimeTable",
    "VelocityModel0D",
    "VelocityModel1D",
    "associate",
    "associate_arrays",
    "associate_tables",
    "resolve_model",
    "station_projection",
    "travel_time_table",
]
