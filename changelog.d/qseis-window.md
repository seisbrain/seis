### Fixed

- `greens.qseis.compute` could leave out a layer whose reflection arrives in a short window, as it took the reflection's time from two rays far apart: 100 km away in a crust 30 km thick, a 2 s window was up to 10 % of the largest trace off. A reflection just after the window's end counts too, as the band-limited trace rings before it.
- `greens.qseis.compute` keeps the waves of slow layers and the near field. It ended the sum over wavenumbers by the fastest layer between source and receiver, and smoothed the near field over up to a wavelength at the Nyquist frequency. The sum now goes as far as the slowest layer needs, or until the wave can no longer cross from source to receiver, whichever comes first, and the smoothing is a small part of each source-receiver distance. **Most stores change**; the largest change of a trace, of its own peak, was (weak traces change most):

  | Store, a layered crust, receivers at the surface | Source at 2 km | Source at 10 km |
  |---|---|---|
  | 10 Hz, 1 to 30 km | 5 % | 0.6 % |
  | 2 Hz, 1 to 30 km | 290 % | 11 % |
  | 2 Hz, 50 to 500 km | 2.5 % | 0.8 % |
  | 0.5 Hz, 10 to 100 km | 93 % | 92 % |

  A source 500 m deep changes by 55 % at 10 Hz (0.5 to 9.5 km). In a whole space it was up to 62 % of the largest trace off the closed form and is now within 3.3 %; sources at 2 to 10 km between 0.02 and 0.1 Hz were 55 % off and are within 3.1 %; with source and receiver at one depth, distances of 0.1 to 1 km at 5 Hz were 64 to 100 % off and are within 1.5 %. Stores with a slowness window (`slw`) change only where a short window left out a layer (above); those of `greens.qseis.legacy.compute` do not change.

  Most stores take up to 10 % longer. Near sources and low rates take two to five times as long, source and receiver at one depth ten times and more, with 30 m of soft ground (250 m/s) on top 33 times. At one depth, distances far below a wavelength take minutes, or are refused with an error that says what to change.
