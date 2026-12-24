# Notes: seis-slopes

The local slopes of arrivals on a dense array, by the semblance of Neidell and Taner (1971, doi:10.1190/1.1440186). There is no original program, and no code of one was read: the scan is written from the definition of the semblance.

## What is compared

- `tests.rs` holds the scan written out, sums over each window one by one, which gives the same to 1e-9 with missing samples, one infinite, and distances in falling order (`it_is_the_scan_of_the_definition`).
- `tests/waveform/test_waveform_slopes.py` holds a second one in numpy, on `numpy.interp`, and records of known slopes.

## Choices

1. **Windows are whole for every slope, or there is no result.** Near the ends of the record a steep slope would have fewer channels than a gentle one, and fewer channels have a larger semblance by chance. So the ends are NaN, as `stalta` has them until its window is full. Test: `the_ends_of_the_record_have_no_slope_and_the_outer_channels_do`.
2. **Missing samples are left out**, and the number of channels in the semblance is that of each row of samples. A row counts where more than half of the channels of the window have a sample, and more than half of the rows of a window have to count, for every slope: one channel alone would agree with itself. At the first and the last channel, the middle channel and those to one side are just enough. Tests: `missing_channels_are_left_out`, `one_channel_alone_does_not_agree_with_itself`.
3. **The sums of the windows are never taken off again.** A running sum that adds a sample and takes off another keeps the rounding error of a loud arrival, which is then larger than the quiet after it. Here a sum is the end of one block and the start of the next (as in the filter of van Herk and of Gil and Werman for the largest value), which costs three additions for any length. Test: `silence_has_no_slope_even_after_a_loud_arrival`.
4. **The step of the scan** moves the farthest channel of a window by a sample at most, and a parabola through the largest semblance and its neighbours gives the slope between two steps. Median error in samples per channel, over three slopes that are not on the grid, without and with the parabola, windows of 9 channels and 21 samples:

   | Frequency (cycles per sample) | Noise | Step 2 | Step 1 | Step 0.5 |
   |---|---|---|---|---|
   | 0.04 | none | 0.170, 0.006 | 0.080, 0.000 | 0.020, 0.000 |
   | 0.04 | as the signal | 0.170, 0.068 | 0.080, 0.039 | 0.045, 0.051 |
   | 0.08 | none | 0.170, 0.024 | 0.080, 0.002 | 0.020, 0.001 |
   | 0.08 | as the signal | 0.170, 0.040 | 0.080, 0.019 | 0.020, 0.020 |
   | 0.16 | none | 0.170, 0.072 | 0.080, 0.006 | 0.020, 0.002 |
   | 0.16 | as the signal | 0.170, 0.077 | 0.080, 0.013 | 0.020, 0.010 |
   | 0.30 | none | 0.170, 0.119 | 0.080, 0.018 | 0.020, 0.005 |
   | 0.30 | as the signal | 0.170, 0.114 | 0.080, 0.024 | 0.020, 0.008 |

   The noise is white, and none of the three slopes is near a whole number of samples per channel, where such noise has a larger error (5).

   With a step of 4 the scan misses the arrivals of the highest frequency. On two DAS records (an earthquake off Chile and an icequake), how well channels left out are predicted along the slopes changes by 0.01 at most with any of these.
5. **Samples between two are interpolated linearly**, which weakens the highest frequencies, most of all halfway between two samples, where white noise keeps half of its energy. The energies in the semblance are those of the interpolated samples, so noise that is weakened counts less against a slope, and slopes in unfiltered noise lean towards half a sample per channel. Median error and mean error in samples per channel, for a pulse of 15 Hz sampled at 500 Hz, windows of 9 channels and 31 samples, 12 records of white noise of 0.2 and 0.5 of the amplitude, read on the arrival:

   | Slope (samples per channel) | Noise 0.2 | Noise 0.5 | Noise 0.2, filtered (5 to 30 Hz) | Noise 0.5, filtered |
   |---|---|---|---|---|
   | 1 | 0.19, 0.00 | 0.28, 0.00 | 0.03, 0.00 | 0.08, 0.00 |
   | 2 | 0.19, 0.00 | 0.28, 0.01 | 0.03, 0.00 | 0.08, 0.00 |
   | 1.85 | 0.10, -0.10 | 0.15, -0.08 | 0.03, 0.00 | 0.08, 0.00 |
   | 1.5 | 0.05, 0.00 | 0.16, 0.01 | 0.03, 0.00 | 0.07, 0.00 |

   Records filtered to the band of the arrivals have no lean, since interpolation weakens little there; the test is `test_filtered_records_do_not_lean_towards_half_samples` (Python). Other interpolations were tried in numpy. For a slope of 1 without a filter, a cubic B-spline over 4 samples has errors of 0.04 and 0.16 at the two noises, and a windowed sinc over 12 samples 0.06 and 0.22. The energies interpolated instead, (1 - f) a² + f b², give 0.02 and 0.03 there, but lean by 0.02 to 0.07 at a slope of 1.85, also in filtered and in clean records. None is better than the linear one on filtered records, and the B-spline helps only as a low-pass filter that the user does not see. So the interpolation stayed linear, and the filter is the user's.
6. **The semblance is that of the best slope tried**, not of the slope between two that the parabola gives, which is not measured.
7. **The ends of the range are no result.** Where the first or the last slope tried has the largest semblance, the top may lie outside the range, so both results are NaN. At least three slopes are tried. The numbers on this page and in the guide that were measured on DAS records count the slopes at the ends in. Test: `a_steeper_arrival_than_the_range_has_no_slope`.
8. **Samples more than some 1e150 times smaller than the largest of the record** count as zero: the record is scaled by its largest sample, so that no square overflows.

## Performance

A record of 1000 channels of 1050 samples with 51 slopes and windows of 9 channels takes 0.11 s on 16 threads and 0.53 s on one (Intel i7-11800H, 8 cores, the best of three, with other work going on), for windows of 21 and of 201 samples alike. The numpy scan takes 11 to 14 s. Results do not depend on the number of threads (`any_number_of_threads_gives_the_same`).

## Smoothing along the slopes, tried and not built

The mean of the channels nearby along the slopes was to become a function of its own if it predicted channels left out of real records better. One channel in six was set to NaN, and compared with the mean of the 2, 4, 6 or 8 others nearest to it, taken along the slope that the scan gives there. Median correlation, for all samples and for those with a semblance of at least 0.5:

| Record | 2 channels | 4 | 6 | 8 | 2, plain mean |
|---|---|---|---|---|---|
| Icequake, 20 to 150 Hz, channels 10 m apart | 0.65, 0.70 | 0.74, 0.78 | 0.75, 0.79 | 0.75, 0.80 | 0.58, 0.61 |
| Chile, S, 1 to 4 Hz, 20 m | 0.80, 0.91 | 0.65, 0.83 | 0.61, 0.80 | 0.58, 0.78 | 0.84, 0.92 |
| Chile, P, 1 to 4 Hz | 0.70, 0.86 | 0.54, 0.77 | 0.49, 0.73 | 0.47, 0.71 | 0.79, 0.90 |
| Chile, S, 2 to 10 Hz | 0.45, 0.83 | 0.40, 0.74 | 0.36, 0.70 | 0.35, 0.68 | 0.53, 0.82 |

It helps for one clear arrival in noise, and takes signal away from the earthquake, also where the semblance is high. So it was not built.
