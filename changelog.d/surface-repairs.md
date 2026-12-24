### Fixed

- `seis.surface.measure_dispersion`: where a curve bends, the filter's width moves the maximum of the envelope. Half of that was taken out of the arrival time, now all of it is. In a crustal model without noise, the largest error of the group velocities falls from 0.25 to 0.13 %. On records of two earthquakes they change by 0.06 % in the median and by 1.3 % at most.
