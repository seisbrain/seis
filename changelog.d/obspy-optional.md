### Changed

- ObsPy is optional: `pip install "seis[obspy]"` adds it, for results as ObsPy's objects and for the file formats that only ObsPy reads. miniSEED, SAC, QuakeML, StationXML, every program and `seis test` run without it; `seis.pick.seisbench` needs it, as SeisBench does.
- `seis test` compares the waveform processing and the response removal with closed forms instead of with ObsPy.
