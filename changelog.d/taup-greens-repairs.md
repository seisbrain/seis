### Added

- `seis.greens.seismograms` and `basis_seismograms` give a `RiskySettingWarning` for a moment tensor that is made from depths of the store in different layers. Its seismograms jump at the top of a layer: at 1900 m between depths at 1800 and 2000 m, with a layer that begins at 2000 m, they were 28 % off without a word. The message says what to do: one more source depth 1 mm above the top of the layer (0.8 % off). No result changes.
- `seis.greens.seismograms` refuses sources so far apart in time that one record of them all can't be meant (more than 2²⁸ samples for all stations together), and names their span. It ran until the memory was full.

### Fixed

- `seis.taup`: a source in a layer above a slower one has its first arrivals. In layers of 5.0, 6.2, 5.5, 6.6 and 8.0 km/s (tops at 0, 5, 12, 20 and 35 km) the first P from 6 km depth was up to 1.2 s late from 120 to 150 km and the first S up to 2.3 s, and from 5.25 km there was no P from 64 to 67 km. This concerns `travel_times`, `travel_time_table`, `travel_time_grids`, `seis.taup.compat` and the tables that `seis.associate.real` makes, in layered models with a layer slower than one above it; ObsPy has the same fault. The bundled models and those without a slower layer keep every digit.
- The pages of `seis.taup` say how far distances between geographic latitudes on a sphere are off (the first P of a far event by 0.6 s in the median and 2.3 s at most, of 300 pairs), how its grids differ from those of `seis.locate.nonlinloc` (0.21 s for P at 300 km, not near the surface), and that an event 1500 m above a valley station has its S up to 0.53 s late, not 0.65 s.
- The docstring of `datum` in `seis.taup` and the guide say that without it far events arrive earlier, not later, at a higher station (0.3 s for 2000 m at 30 degrees), and to give it for them.
- The pages of `seis.greens` say that every source of a record but the earliest loses up to 4.9 % at a tenth of the sampling rate and 29 % at a quarter of it, and that a `sampling_rate` four times the store's leaves 1.9 % of that.
- The docstring of `seis.greens.source` says that `depth` is below sea level, not below the model's top, and that of `seis.greens.seismograms` that all sources are summed into one record for each station, and which columns a table of stations must have.
