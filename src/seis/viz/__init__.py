"""
Pictures of what seis reads and computes, with matplotlib (the extra
`seis[viz]`).

Every function draws on one matplotlib axes and returns it. `map_events()` and
`section()` draw earthquakes in map view and in depth, `records()` waveforms
with their picks, `magnitude_frequency()` the magnitudes of a catalog,
`dispersion()` curves and images of surface waves, and `response()` that of an
instrument.
"""

from seis.viz._events import magnitude_frequency, map_events, section
from seis.viz._waves import dispersion, records, response

__all__ = [
    "dispersion",
    "magnitude_frequency",
    "map_events",
    "records",
    "response",
    "section",
]
