### Changed

- The channels of a miniSEED or SAC file lie along `seed_id`, a dimension whose labels are their ids `NET.STA.LOC.CHA`, and their channel code is the coordinate `channel`, as in the tables of seis. They were numbered along `channel`, with the code in `seed_channel`, which is not read any more. The same holds for the patches of `seis.Patch.from_obspy`, `seis.Patch.from_timeseries` with ids, `greens.seismograms` and the probabilities of the model pickers. Channels without ids, as those of a DAS cable, keep their numbered `channel` or their `distance`.

  | Before | Now |
  |---|---|
  | `select(seed_channel="*Z")` | `select(channel="*Z")` |
  | `get_array("seed_channel")` | `get_array("channel")` |
  | `select(channel=(k, k + 1), samples=True)` | `select(seed_id=(k, k + 1), samples=True)` |
  | `transpose("time", "channel")` | `transpose("time", "seed_id")` |
  | `correlate(channel=0)` | `correlate(seed_id="IU.ANMO.00.BHZ")`, `correlate(seed_id=0, samples=True)` |
  | `correlate(channel=None)`, `source_channel` | `correlate(seed_id=None)`, `source_seed_id` |

- `correlate` takes the labels of a dimension of text, such as SEED ids, and the sources keep them in the result. A label that several channels have is refused; `samples=True` takes positions.
- `write()` refuses a patch whose channels have no ids, only numbers or distances, as miniSEED and SAC, and says how to give them.
- A patch of a miniSEED file has no attrs `tag`, `mseed_encoding` and `mseed_record_length`. So files of one channel whose encoding or record length differs join with `chunk(time=None)`, without `conflict="drop"`.
- The index of a directory, which `seis.spool("archive")` keeps, is made anew at the first call.
