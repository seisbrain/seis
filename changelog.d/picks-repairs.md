### Added

- `octo.associate` gives a `SuspectPickWarning` when many S picks of its events are at the time of their station's P pick, as pickers of horizontal channels give them: they make the depths kilometres too shallow. The Phase picking guide has the lines that leave them out.
- `octo.associate` and `real.associate` give a `SearchEdgeWarning` for events at the bottom of the depths searched (Octo also at the top, below stations higher up), and for a range of depths of less than 500 m, which was probably meant in km.
- `real.associate` gives an `EventSkippedWarning` when more than one in ten candidate events are left out by `std0` or `nxd`, with the number by each.
- `pick.ar_aic` gives a `SuspectPickWarning` for records longer than 300 s, as it picks one P and one S in each. The Phase picking guide tells how to pick P and S of continuous records.
- `select.phase_picks` takes a pick table without events too.

### Changed

- For Octo and REAL a station is a network and station code. Two sensors of a station (location codes) no longer count as two stations in the minima and in `associated_station_count`, which made false events of P picks. The tables of `octo.station_tables` are named `NET.STA`, not `NET.STA.LOC`: compute those written before again. Where sensors with picks are at different positions, both take the place of the first location code among them, whatever the order of picks and stations, and the `StationPositionWarning` names it. `octo.station_tables`, which knows no picks, takes the first location code of the stations.
- `real.associate` has no limit `nxd` on the distance of the nearest station unless it is given, as the limit of 0.5 dropped most events under networks of a few km. `legacy_real=True` and `real.compat` keep REAL's 0.5.
- `pick.polarity` leaves picks after the first motion `"undecidable"`, with a `SuspectPickWarning`: their polarities were those of a later swing. Refine such picks first (`pick.refine`). A pick without enough good record before it to tell gets no polarity, with a `PickSkippedWarning`.
- `real.associate` refuses a `search_radius` below 100 m, which is one in REAL's degrees.
- Of a station's picks of a phase within a window, `real.associate` takes the one of largest `probability`, whatever their order. REAL compares each only with the one before it, so that it could take a less probable one: `legacy_real=True` keeps that.
