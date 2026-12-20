### Changed

- The guides use `seis.Patch` and `seis.Spool` throughout. [Process waveforms](https://seisbrain.github.io/seis/user-guide/waveform.html) is new, with a table of ObsPy's methods and theirs. Note that `pass_filter` runs forward and back unless it is given `zerophase=False`, where `filter` runs forward only.
