### Fixed

- `greens.qseis.compute` keeps the waves of slow layers and the near field. It ended the sum over wavenumbers by the fastest layer between source and receiver, and smoothed the near field over up to a wavelength at the Nyquist frequency. The sum now goes as far as the slowest layer of the model needs, and the smoothing is a small part of the smallest distance. **Every store changes**, by this much at most (of the peak of any trace; weak traces change most):

  | Store, a layered crust | Source at 2 km | Source at 10 km |
  |---|---|---|
  | 10 Hz, 1 to 30 km | 5 % | 0.2 % |
  | 2 Hz, 1 to 30 km | 290 % | 11 % |
  | 2 Hz, 50 to 500 km | 2.5 % | 0.8 % |
  | 0.5 Hz, 10 to 100 km | 93 % | 92 % |

  A source 500 m deep changes by 55 % at 10 Hz (0.5 to 9.5 km). It was up to 62 % of the largest trace off the closed form in a whole space and is now within 3.2 %; sources at 2 to 10 km between 0.02 and 0.1 Hz were 55 % off and are within 3.1 %. Most stores take 10 to 25 % longer, those of near sources or low rates two to five times as long, and those with 30 m of soft ground (250 m/s) at 5 Hz ten times; at 40 Hz such a store is refused as too much work (lower `max_frequency`). `greens.qseis.legacy.compute` is unchanged.
