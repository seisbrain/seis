"""What a spool holds: its channels, and the gaps between their records."""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis.core import _lanes
from seis.core.select import NSLC
from seis.core.times import seconds_since

#: How far from where a record ends the next one may start and still go on, in
#: sampling intervals, and the precision of times that is added to it (s): as
#: `seis.Spool.chunk()` joins them.
TOUCHING, PRECISION = 0.2, 1.001e-9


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
    place = records.groupby([lanes.patch, "seed_id"]).cumcount()
    records["sampling_rate"] = records.groupby("seed_id")["sampling_rate"].transform(
        lambda rates: _lanes.equal_rates(rates.to_numpy())
    )
    by = ["seed_id", "sampling_rate", place]
    return records, records.groupby(by, sort=False).ngroup().to_numpy()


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
    order = np.lexsort((records["endtime"], records["starttime"], channel))
    records, channel = records.iloc[order], channel[order]
    # (a record can end before an earlier one does: the next goes on from the
    # latest end of those before it)
    reach = records.groupby(channel)["endtime"].cummax()
    after = np.flatnonzero(channel[1:] == channel[:-1]) + 1
    table, reach = records.iloc[after], reach.iloc[after - 1].to_numpy()
    step = 1.0 / table["sampling_rate"].to_numpy()
    start, end = table["starttime"].to_numpy(), table["endtime"].to_numpy()
    late = seconds_since(start, reach) - step
    table = pd.DataFrame(
        {
            **table[["seed_id", *NSLC, "sampling_rate"]],
            "starttime": reach,
            "endtime": start,
            "duration": seconds_since(start, np.minimum(reach, end)) - step,
        }
    )
    apart = np.abs(late) > TOUCHING * step + PRECISION
    return table[apart].reset_index(drop=True)
