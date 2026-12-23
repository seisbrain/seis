### Fixed

- `seis.read_inventory` skips an empty response stage whatever its number, and takes a pole or zero with a part that is not a number also in files that are left to ObsPy, as ObsPy's reader does. The second holds for `seis.Inventory.from_obspy` too.
