### Changed

- The pickers are seven functions, `trigger`, `filterpicker`, `baer`, `ar_aic`, `model_pick`, `refine` and `polarity`, beside `characteristic`, `model_detection`, `model_characteristic` and `weights`. All options are by name, with their defaults in the signature; those that differ from method to method (`trigger`, `characteristic`, `polarity`) or from weights to weights are in the guides ([pickers](../docs/user_guide/pick.qmd#options), [models](../docs/user_guide/model_pick.qmd#settings)). The picks are the same. What to write:

  | Before | Now |
  |---|---|
  | `pick.trigger(st, "classic")`, `pick.characteristic(st, "classic")` | `pick.trigger(st, method="classic")`, `pick.characteristic(st, method="classic")` |
  | `trigger(st, "filterpicker")` | `filterpicker(st)`, whose picks are confirmed and at the onset |
  | `ar_aic(st, low=1, high=20)` | `ar_aic(st, frequency_min=1, frequency_max=20)` |
  | `ar_aic(st, s_pick=False)` | select the P picks, `picks[picks["phase_hint"] == "P"]` |
  | `baer(st, noise_window=1)`, `polarity(st, picks, noise_window=1)` | `noise_length=1` |
  | `polarity(st, picks, method="sign", window=0.03)` | `window_length=0.03` |
  | `refine(st, picks, window=(1.0, 0.5))` | `refine(st, picks, pre=1.0, post=0.5)` |
  | `filterpicker(st, legacy_filterpicker110=True)`, `ar_aic(st, legacy_obspy=True)` | `pick.legacy.filterpicker(st)`, `pick.legacy.ar_aic(st)` |
  | `overlap`, `blinding`, `stacking`, `strict`, `flexible_horizontal_components`, `zerophase_resample` and `batch_size` of SeisBench | `pick.model_pick(st, settings={"overlap": 20.0})`, lengths in seconds |
  | the `strength` of a model's picks | `probability`, which REAL reads as the weight of a pick |
  | `seis.pick.seisbench.pick(model, st, P_threshold=0.1)` | `pick.model_pick(st, model, p_threshold=0.1)` |
  | `seis.pick.seisbench.characteristic(model, st)` | `pick.model_characteristic(st, model)` |
  | `filterpicker_arrays(x, 100.0)` and the other functions of arrays | `filterpicker(seis.Patch.from_timeseries(x, start=..., step=0.01, channel="XX.A..HHZ"))` |
  | `DEFAULTS` | the signatures and the guides |
- `pick.polarity` leaves the picks of `pick.trigger` unchanged, with a `PickSkippedWarning`, until `pick.refine` has moved them. They come after the first motion and got the polarity of a later swing: of 1,800 weak synthetic arrivals 1,711 got one, all of them wrong. `pick.refine` writes its own `method_id` into the picks that it moves.
- The guide's recipe for [continuous records](../docs/user_guide/pick.qmd#continuous-p-and-s) refines picks on the raw records, and says to measure polarities there too. On records high-passed near the wave's frequency, as the recipe had them, polarities can be wrong with a high probability.
- Pickers: errors in place of silent choices. An option of another method (`trigger(st, method="z", lta=10)`, `polarity(st, picks, method="sign", min_probability=0.9)`); no channel to pick at all, which gave an empty table; a threshold of a model that is no probability, that of the weights too: PhaseNet's `iquique` weights have 1.12 for P and found none; a `blinding` that covers the whole window; `strict` where no instrument has all components of the model; an `sta` that is not shorter than `lta` in samples (0.1 and 0.11 s at 10 Hz are 1 sample each, whose ratio is always 1); `phases` that are not a dict.
- `pick.model_pick` and its siblings ask for waveforms at one rate where a record's clock drifts from the sampling rate of its file by a sample or more: `waveforms.resample(time=0.01)`. They followed such clocks, and read records of some rates whole (2.6 GB for 6 hours). A clock that drifts less is taken as one at the rate of the file, and the times of its picks are off by less than a sample.
- `pick.model_pick` with a SeisBench model takes a hydrophone (`HDH`) for an instrument of its own, no longer for a part of each seismometer beside it. For a model that reads both, give its channel the seismometer's code (`HHH`).

### Removed

- `SuspectPickWarning`, and the search of `pick.polarity` for picks after the first motion. It goes by the picker instead: see above.
- `seis.pick`: `trigger_onset_arrays`, all other functions on arrays, `empty_picks`, the option `delete_long` of `trigger`, and the constants `DEFAULTS`, `EXTRA_COLUMNS`, `METHODS`, `POLARITY_COMMENT`, `POLARITY_METHODS` and `POLARITY_STATUS`.
- `seis.pick.seisbench` (`pick`, `characteristic`, `picks_table`, `detections_table`, `annotations`). `model_pick`, `model_detection` and `model_characteristic` take a SeisBench model.
- `seis test` no longer checks the conversion of SeisBench's picks, and none of its checks is skipped any more.
