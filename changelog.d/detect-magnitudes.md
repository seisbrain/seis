### Fixed

- `seis.detect.scan`: the noise that is taken off a detection is the median energy of the ten windows before it, not that of the one before, which may hold another earthquake. Where one came 5 to 14 s earlier, the magnitudes of events half like the known ones were 0.17 too small on average, and those of events nearly equal to them 0.04.
- `seis.detect.scan`: the `magnitude_uncertainty` counts how much the energy of the noise changes from window to window, as the records of noise show it. In noise of mostly low frequencies it was 3 to 5 times too small for events near the noise.
- `seis.detect.make_detectors`: the noise is taken off the `amplitude` of the known events too. Magnitudes from known events with 0.6 to 2.5 times the energy of the noise were 0.09 too small, and 0.03 with 1 to 10 times. A known event that is not above the noise has no amplitude, and no magnitude comes from it.
- The About page of subspace detection has the errors of times and magnitudes for a detector of each event, the default. The stated uncertainties of its picks are somewhat too small. It also says how often an event in coloured noise has a second detection.
- The guide and `seis.detect.associate` say which events count as known, those that the detectors were made of, and that the detections of several days are joined before the call. The guide takes the new events by their author.
