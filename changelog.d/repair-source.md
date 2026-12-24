### Changed

- `seis.source.spectra` uses a record up to 0.8 of its Nyquist frequency at most, whatever `freqmax` says. Up to the Nyquist frequency, a fit took the anti-alias filter for attenuation: records of 20 samples/s with the default `freqmax` of 30 Hz gave 1.6 to 11 times the true stress drop. Records of 75 samples/s and more give the same as before with the default band.
- `seis.source.decompose_moment_tensor` cites Vavryčuk (2015), whose parts it gives. It named a paper of 2001, whose parts differ where the isotropic and the CLVD part have opposite signs.
- `seis.source.local_magnitudes` warns when it takes records that state no units for Wood-Anderson displacement. An ObsPy stream of ground velocity, given without `wood_anderson()`, gave magnitudes 1.6 to 1.8 too low without a word.
- `seis.source.decompose_moment_tensor` reads a table by the names `m_rr`, `m_tt`, `m_pp`, `m_rt`, `m_rp` and `m_tp` of its columns, and names those that are missing. It read the columns by their place: in another order they gave another mechanism.
