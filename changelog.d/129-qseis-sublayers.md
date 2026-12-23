### Changed

- `seis.greens.qseis` divides the gradients of a model into at most 8,192 sublayers (`LIMITS["max_sublayers"]`, 65,536 before), as the time of its first arrivals grows with their square (#129). The error says how many the model would have. With the default `gradient_resolution`, ak135, iasp91 and PREM have up to 1,100.
