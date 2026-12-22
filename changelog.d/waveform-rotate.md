### Added

- `seis.waveform.rotate` rotates the components of each station in patches, spools and streams: `"NE->RT"` and `"RT->NE"` with a back azimuth for each station, and `"->ZNE"` for channels of any orientation (`Z12`, `123`, `UVW`, turned or tilted sensors) with the azimuths and dips of an inventory. Components are paired across patches, and only the stretches that all of them cover are rotated.
- `seis.pick.ar_aic` and the functions that pair components take sampling rates that are the same to 1 part in 100,000 as one.
