### Changed

- The guides use `seis.Patch` and `seis.Spool` throughout. [Process waveforms](https://seisbrain.github.io/seis/user-guide/waveform.html) is new, with a table of ObsPy's methods and theirs. Note that `pass_filter` runs forward and back unless it is given `zerophase=False`, where `filter` runs forward only. It also pads the ends of a record first, where `filter(..., zerophase=True)` starts from zero, so the samples near the ends differ, by a lot in a record with an offset.
