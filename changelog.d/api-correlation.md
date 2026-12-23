### Changed

- `seis.waveform.correlation_differential_times` has six options (`max_separation`, `min_obs`, `components`, `pre`, `post`, `max_lag`), whose defaults are in its signature, and `settings` for the rest ([guide](../docs/user_guide/xcorr.qmd#settings)). `cluster` and `trim_to` have theirs in the signature too. What to write:

  | Before | Now |
  |---|---|
  | `min_links`, `min_observations` | `min_obs`: counts the pairs of picks that were measured, no longer all that there are |
  | `channels={"P": "Z", "S": "NE12"}` | `components={"P": "Z", "S": "NE12"}` |
  | `channels={"S": ""}` | `components={"P": "Z"}`: only the phases that are named are measured, and count for `min_obs` |
  | `combine="best"`, `allow_negative=True` | `settings={"combine": "best", "allow_negative": True}` |
  | `waveforms` of several sampling rates | `spool.resample(time=(40.0, "Hz"))` first |
  | `waveforms` for the first instrument by code, whatever the picks name | `spool.select(channel="HH*")` |
  | `clusters.pairs.get_array("status") == 0` | `np.isfinite(clusters.pairs.data)` |
  | `DEFAULTS`, `CLUSTER_DEFAULTS` | the signatures and `wf.SETTINGS` |

- `correlation_differential_times` measures a pair on the instrument that both picks name, if they name the same one and it recorded both, and otherwise on the first by code. Before, it was always the first by code, whatever the picks said. Results change at stations with several instruments whose picks have channel codes; elsewhere they stay the same.
- `correlation_differential_times`: errors in place of silent choices. Two records of a pair at different sampling rates (the faster one was resampled); no pair measured, or no pair of events within `max_separation` or with `min_obs` pairs of picks (an empty table).
- `correlation_differential_times` and `cluster` refine every peak with the cosine. Where none fits, which in tests happened only between samples of unfiltered noise (1 in 1500), the sample itself is the peak, no longer the vertex of a parabola. `seis.dvv.wcc` measures velocity changes with the same rule: its results can change where the records are hardly sampled finely enough for their frequencies.
- `trim_to` cuts a window for each event that a record holds a pick of, in order of time, so it takes continuous records. A record with picks of several events gave none. With clusters, `phase="S"` is an error, as they have no phase.
- `cluster` looks for delays of up to 0.3 s (`max_lag`), as `correlation_differential_times` does, no longer 1 s, which took a second off each end of a window. A `max_lag` that leaves nothing of the longest trace is an error: no pair was compared, and every trace was a cluster of its own. The table `traces` has the `event_id` of windows that `trim_to` cut at a pick.
- `correlation_differential_times`, `cluster`, `trim_to`, `make_detectors` and `scan` refuse waveforms of which there are none, such as after a `select()` that nothing fits.
- `seis.detect`: the detectors and their thresholds are made in one step. Detections, magnitudes and events are the same:

  | Before | Now |
  |---|---|
  | `made = make_detectors(catalog, waveforms, pre=1.0, post=8.0)`, `set_thresholds(made, noise, false_alarm_rate=1.0)` | `make_detectors(catalog, waveforms, noise, pre=1.0, post=8.0, false_alarm_rate=1.0)` |
  | `set_thresholds(made)` | `make_detectors(catalog, waveforms, None, ...)` |
  | `set_thresholds(made, noise, fill_value=0.0)` | `noise` in which the missing channel is zero |
  | `n_dimensions=2` | `energy`, the share that the detectors must capture |

- `seis.detect`: errors where nothing can come out. No detector has the 17 minutes of noise that it needs (all got the thresholds of theory, with a warning); no pick of the catalog has a window in the records; none of the records to scan is of an instrument of the detectors; `associate` is to find events of more stations than have detectors, as with one station and the default of two.
- `seis.detect.associate`: the `time_uncertainty` of a new event counts the sampling interval too, as those of its picks do. It was exactly 0 where the stations agreed on the sample. At 40 Hz and 30 ms it grows by 3 %.

### Removed

- `seis.waveform`: `correlation_differential_times_arrays`, `cluster_arrays`, `CHANNELS`, `DEFAULTS`, `CORRELATION_STATUS`, `CORRELATION_LIMITS`, `CLUSTER_DEFAULTS`, `CLUSTER_STATUS` and `CLUSTER_LIMITS`. `seis.detect`: `set_thresholds`, `statistic_arrays`, and the columns `noise_dimension` and `noise_log_scale` of the table of detectors.
