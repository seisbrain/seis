### Changed

- A code that pandas read as a number is refused in the tables that a user gives (stations, picks and the other event tables, differential times, station delays, receivers, HASH's `sp_ratios`, ISOLA's `station_settings`, the fits of `source.spectral_magnitudes`): a float (`0.0`), and a location that is an integer (`0` for `00`). Before, it was looked for as `"0.0"` or `"0"`, and no response or record was found. The error says how to read the file: `dtype={"location": str}`. A station `1001` may stay an integer.
