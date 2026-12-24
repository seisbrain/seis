### Changed

- `seis.source.spectra` uses a record up to 0.8 of its Nyquist frequency at most, whatever `freqmax` says. Up to the Nyquist frequency, a fit took the anti-alias filter for attenuation: records of 20 samples/s with the default `freqmax` of 30 Hz gave 1.6 to 11 times the true stress drop. Records of 75 samples/s and more give the same as before with the default band.
- `seis.source.decompose_moment_tensor` cites Vavryčuk (2015), whose parts it gives. It named a paper of 2001, whose parts differ where the isotropic and the CLVD part have opposite signs.
