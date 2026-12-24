### Fixed

- `seis.detect.scan`: the noise for a magnitude is measured once all detections are taken out of the records, not while some of them are still in. Which of two equal ones came first was a matter of rounding, and could change a magnitude a little. In made-up sequences of one event in 15 s, half like the known ones, 31 instead of 37 % of the magnitudes are off by more than 0.1, those of events within 10 s of another not counted.
- `seis.detect.scan`: records of up to a minute that lack a channel of the detectors, or are shorter than their window, give the same warning as longer ones. They gave an empty table without a word.
