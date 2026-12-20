"""What a spool holds: its channels, and the gaps between their records."""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis.core import _lanes

#: How far from where a record ends the next one may start, in sampling
#: intervals, and still go on: as `seis.Spool.chunk()` joins them.
TOUCHING = 0.2


def _records(spool) -> tuple[pd.DataFrame, np.ndarray]:
    """Each record (a channel of a patch, in the order of the spool), with the
    codes of its channel; and the number of its channel, in order of
    appearance. A channel has its codes and one sampling rate; channels of one
    patch with the same codes, or none, are told by their place among them."""
    lanes = _lanes.lanes(spool)
    lanes = lanes.take(lanes.npts > 0)
    text = {"seed_id": lanes.ids, **lanes.codes()}
    records = pd.DataFrame(
        {
            **{name: pd.array(codes, dtype="str") for name, codes in text.items()},
            "sampling_rate": lanes.rate,
            "starttime": lanes.start.view("datetime64[ns]"),
            "endtime": lanes.end.view("datetime64[ns]"),
            "n_samples": lanes.npts,
        }
    )
    ids = records["seed_id"]
    place = records.groupby([lanes.patch, ids]).cumcount()
    rate = _lanes.equal_rates(lanes.rate)
    return records, records.groupby([ids, rate, place], sort=False).ngroup().to_numpy()


def channels(spool) -> pd.DataFrame:
    """The table of `seis.Spool.get_channels()`."""
    records, channel = _records(spool)
    of = records.groupby(channel)
    table = of.first()
    table["starttime"], table["endtime"] = of["starttime"].min(), of["endtime"].max()
    table["n_samples"] = of["n_samples"].sum()
    table.insert(len(table.columns) - 1, "n_records", of.size())
    return table.reset_index(drop=True)


def gaps(spool) -> pd.DataFrame:
    """The table of `seis.Spool.get_gaps()`."""
    records, channel = _records(spool)
    start, end = (
        records[name].to_numpy().astype(np.int64) for name in ("starttime", "endtime")
    )
    order = np.lexsort((end, start, channel))
    channel, start, end = channel[order], start[order], end[order]
    # (a record can end before an earlier one does: the next goes on from the
    # latest end of those before it)
    reach = pd.Series(end).groupby(channel).cummax().to_numpy()
    after = np.flatnonzero(channel[1:] == channel[:-1]) + 1
    start, end, reach = start[after], end[after], reach[after - 1]
    table = records.iloc[order[after]].drop(columns="n_samples")
    rate = table["sampling_rate"].to_numpy()
    samples = (start - np.minimum(reach, end)) * (rate / 1e9) - 1.0
    table["starttime"] = reach.view("datetime64[ns]")
    table["endtime"] = start.view("datetime64[ns]")
    table["duration"] = samples / rate
    off = (start - reach) * (rate / 1e9) - 1.0
    return table[np.abs(off) > TOUCHING].reset_index(drop=True)
