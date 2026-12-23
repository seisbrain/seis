### Changed

- `seis.waveform.correlation_differential_times` has six options (`max_separation`, `min_obs`, `components`, `pre`, `post`, `max_lag`), whose defaults are in its signature, and `settings` for the rest ([guide](../docs/user_guide/xcorr.qmd#settings)). `cluster` and `trim_to` have theirs in the signature too. What to write:

  | Before | Now |
  |---|---|
  | `min_links`, `min_observations` | `min_obs` |
  | `channels={"P": "Z", "S": "NE12"}` | `components={"P": "Z", "S": "NE12"}` |
  | `channels={"S": ""}` | `components={"P": "Z"}`: only the phases that are named are measured, and count for `min_obs` |
  | `combine="best"`, `allow_negative=True` | `settings={"combine": "best", "allow_negative": True}` |
  | `waveforms` of several sampling rates | `spool.resample(time=(40.0, "Hz"))` first |
  | `waveforms` for the first instrument by code, whatever the picks name | `spool.select(channel="HH*")` |
  | `clusters.pairs.get_array("status") == 0` | `np.isfinite(clusters.pairs.data)` |
  | `DEFAULTS`, `CLUSTER_DEFAULTS` | the signatures and `wf.SETTINGS` |

- `correlation_differential_times` measures a pair on the instrument that both picks name, if they name the same one and it recorded both, and otherwise on the first by code. Before, it was always the first by code, whatever the picks said. Results change at stations with several instruments whose picks have channel codes; elsewhere they stay the same.
- `correlation_differential_times`: errors in place of silent choices. Two records of a pair at different sampling rates (the faster one was resampled); no pair measured, or no pair of events within `max_separation` (an empty table).
- `correlation_differential_times` and `cluster` refine every peak with the cosine. Where none fits, which in tests happened only between samples of unfiltered noise (1 in 1500), the sample itself is the peak, no longer the vertex of a parabola.
- `cluster`: a `max_lag` of half the length of the longest trace or more is an error. No pair was compared, and every trace was a cluster of its own.
- `seis.detect`: the detectors and their thresholds are made in one step. Detections, magnitudes and events are the same:

  | Before | Now |
  |---|---|
  | `made = make_detectors(catalog, waveforms, pre=1.0, post=8.0)`, `set_thresholds(made, noise, false_alarm_rate=1.0)` | `make_detectors(catalog, waveforms, noise, pre=1.0, post=8.0, false_alarm_rate=1.0)` |
  | `set_thresholds(made)` | `make_detectors(catalog, waveforms, None, ...)` |
  | `set_thresholds(made, noise, fill_value=0.0)` | `noise` in which the missing channel is zero |
  | `n_dimensions=2` | `energy`, the share that the detectors must capture |

- `seis.detect`: errors where nothing can come out. No pick of the catalog has a window in the records; none of the records to scan is of an instrument of the detectors; `associate` is to find events of more stations than have detectors, as with one station and the default of two.
- `seis.detect.associate`: the `time_uncertainty` of a new event counts the sampling interval too, as those of its picks do. It was exactly 0 where the stations agreed on the sample. At 40 Hz and 30 ms it grows by 3 %.

### Removed

- `seis.waveform`: `correlation_differential_times_arrays`, `cluster_arrays`, `CHANNELS`, `DEFAULTS`, `CORRELATION_STATUS`, `CORRELATION_LIMITS`, `CLUSTER_DEFAULTS`, `CLUSTER_STATUS` and `CLUSTER_LIMITS`. `seis.detect`: `set_thresholds`, `statistic_arrays`, and the columns `noise_dimension` and `noise_log_scale` of the table of detectors.
