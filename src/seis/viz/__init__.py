"""
Pictures of what seis reads and computes, with matplotlib (the extra
`seis[viz]`).

Every function draws on one matplotlib axes and returns it. `map_events()` and
`section()` draw earthquakes in map view and in depth, `records()` waveforms
with their picks, `magnitude_frequency()` the magnitudes of a catalog,
`velocity_model()` an earth model, `dispersion()` curves and images of surface waves,
`response()` that of an instrument, `stereonet()` focal mechanisms and stresses,
`source_depth()` the fit of a moment tensor at each trial depth, and `spectra()` those
of earthquakes with their fits.

Several calls can draw on one axes (`ax=`): each takes the next colour, marker or
line style, and knows nothing else of the others. Give all of them the same units,
centre or reference time.
"""

from seis.viz._earth import velocity_model
from seis.viz._events import magnitude_frequency, map_events, section
from seis.viz._source import source_depth, spectra, stereonet
from seis.viz._waves import dispersion, records, response

__all__ = [
    "dispersion",
    "magnitude_frequency",
    "map_events",
    "records",
    "response",
    "section",
    "source_depth",
    "spectra",
    "stereonet",
    "velocity_model",
]
