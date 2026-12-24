### Fixed

- Hypoinverse: in a model of one layer, stations within some 100 m of a source a few metres deep or less were up to 14 ms early (at 5 km/s), as in the original. The ray is straight now. `hypo.legacy.locate` keeps the original's times.
- `hypo.io.write_archive` refuses an epicentre whose latitude or longitude is 0 to 0.01 minutes: a 0 in the file means that there is none, and `hypo.io.read_inputs` then refused the file or lost the epicentre.
- `hypo.io.read_inputs` counts the stations of picks of weight code 4 and more, and of channels of weight 0, for the height from which it converts a trial depth, as Hypoinverse and `write_archive` do. Before, a depth could come back shifted where the closest stations had such picks alone. `locate` counts only the picks it uses, so with `fix_depth` such a depth is held where it is below sea level (at the model top if it is above that), not at the file's depth below the top.
