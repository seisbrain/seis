# Changelog

## Unreleased

- seis runs in the browser: each release has a wheel for [Pyodide](https://pyodide.org), from its version 314.1 on ([Installation](https://seisbrain.github.io/seis/user-guide/installation.html#in-the-browser)).
- `seis.associate.octo.associate()` and `seis.associate.real.associate()` take `min_p_and_s_picks`, the fewest stations of an event with both a P and an S pick, as PyOcto and REAL do. It is 0 by default.
- The `PoorFitWarning` of `seis.locate.hypodd.relocate()` about groups that no differential time links names the events outside the largest group. It gave the sizes of the groups.
- A DataFrame or CSV file of picks without the column `station` is an error that says so. It counted as a table of events, with "events has repeated event ids".
- `seis.pick.trigger()` refuses a `trigger_threshold` above `lta / sta`, the largest value that the ratio can have. It gave an empty table, as for a quiet record.
- `seis.test.reference.growclust.relocate()` reads the day 32 or 0 that the original GrowClust writes where an origin moves past midnight into another month. It stopped with a `ValueError`.
- `seis.test.reference.hypodd.relocate()` raises `ProgramError` where the original HypoDD stops because its arrays are too small. It gave the catalog back with no event relocated.
- In `seis.test.reference`, which runs the original programs, options have the names of seis's own functions. `isola.invert()` and `dvv.run()` take `frequency_min` and `frequency_max` in place of `freqmin` and `freqmax`, `pick.trigger()` takes `trigger_threshold` and `detrigger_threshold` in place of `on` and `off`, and `pick.ar_aic()` takes no options.
- `seis.catalog.fault_planes()` takes the location errors off before it fits a plane. Its dips were up to 20 degrees too steep where depth errors were more than a tenth of a fault's width. Events along a line hardly ever give a plane now, and a fault narrower than about 3.5 depth errors can be missed.
- New resource ids end in 32 hexadecimal digits without dashes, and take a tenth of the time.

## 0.0.1 (December 2026)

The first release: the programs on the [home page](https://seisbrain.github.io/seis/), each compared with its original where there is one ([About seis](https://seisbrain.github.io/seis/about/seis.html)), and [35 case studies](https://seisbrain.github.io/seis/case-studies/) that put them to use.

seis is highly experimental. From here on this page has what changes from one release to the next, and what to write in place of a name that is gone.
