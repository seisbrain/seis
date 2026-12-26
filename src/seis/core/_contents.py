"""What a spool holds: its channels, and the gaps between their records."""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis._seis import patch as _bindings
from seis.core import _lanes, _warn
from seis.core.select import NSLC
from seis.core.times import seconds_since
from seis.warnings import MissingWaveformWarning

#: How far from where a record ends the next one may start and still go on, in
#: sampling intervals, and the precision of times that is added to it (s): as
#: `seis.Spool.chunk()` joins them.
TOUCHING, PRECISION = 0.2, 1.001e-9

#: The last columns of the table of channels.
COUNTS = ["n_channels", "n_records", "n_samples"]


def _records(spool) -> tuple[pd.DataFrame, np.ndarray]:
    """Each record (a channel of a patch, in the order of the spool), with the
    codes of its channel; and the number of its channel, in order of
    appearance. A channel has its codes and one sampling rate. The channels of
    a patch that have the same codes, or none, are one, a cable."""
    lanes = _lanes.lanes(spool)
    lanes = lanes.take(lanes.npts > 0)
    text = {"seed_id": lanes.ids, **lanes.codes()}
    records = pd.DataFrame(
        {
            **{name: pd.array(codes, dtype="str") for name, codes in text.items()},
            "sampling_rate": lanes.rate,
            "time_min": lanes.start.view("datetime64[ns]"),
            "time_max": lanes.end.view("datetime64[ns]"),
            "n_samples": lanes.npts,
        }
    )
    records["sampling_rate"] = records.groupby("seed_id")["sampling_rate"].transform(
        lambda rates: _lanes.equal_rates(rates.to_numpy())
    )
    of = records.groupby([lanes.patch, "seed_id"], sort=False).ngroup().to_numpy()
    first, n_channels = np.unique(of, return_index=True, return_counts=True)[1:]
    records = records.iloc[first].assign(n_channels=n_channels.astype(np.int64))
    order, last = np.argsort(of, kind="stable"), np.cumsum(n_channels)
    cables: dict[tuple, int] = {}
    cable = np.zeros(len(records), dtype=np.int64)  # (0: one channel with codes)
    for k in np.flatnonzero((n_channels > 1) | (records["seed_id"] == "...")):
        rows = lanes.row[order[last[k] - n_channels[k] : last[k]]]
        labels = _labels(spool[int(lanes.patch[first[k]])], rows)
        cable[k] = cables.setdefault(labels, len(cables) + 1)
    by = ["seed_id", "sampling_rate", cable]
    return records, records.groupby(by, sort=False).ngroup().to_numpy()


def _labels(patch, rows: np.ndarray) -> tuple:
    """What tells these channels of a patch from those of another cable: their
    labels along the dimension beside time, as `seis.Spool.chunk()` does."""
    for dim, coord in patch.coords.items():
        if dim != "time" and dim in patch.dims and not coord._raw.is_blank:
            return dim, str(coord.dtype), *coord.values.take(rows).tolist()
    return (len(rows),)


def channels(spool) -> pd.DataFrame:
    """The table of `seis.Spool.get_channels()`."""
    records, channel = _records(spool)
    of = records.groupby(channel)
    table = of.first()
    table["time_min"], table["time_max"] = of["time_min"].min(), of["time_max"].max()
    table["n_samples"] = of["n_samples"].sum()
    table["n_records"] = of.size()
    columns = [*table.columns.drop(COUNTS), *COUNTS]
    return table[columns].reset_index(drop=True)


def gaps(spool) -> pd.DataFrame:
    """The table of `seis.Spool.get_gaps()`."""
    records, channel = _records(spool)
    order = np.lexsort((records["time_max"], records["time_min"], channel))
    records, channel = records.iloc[order], channel[order]
    # (a record can end before an earlier one does: the next goes on from the
    # latest end of those before it)
    reach = records.groupby(channel)["time_max"].cummax()
    after = np.flatnonzero(channel[1:] == channel[:-1]) + 1
    table, reach = records.iloc[after], reach.iloc[after - 1].to_numpy()
    step = 1.0 / table["sampling_rate"].to_numpy()
    start, end = table["time_min"].to_numpy(), table["time_max"].to_numpy()
    late = seconds_since(start, reach) - step
    last = np.minimum(reach, end)  # (its own end for a record within another)
    table = pd.DataFrame(
        {
            **table[["seed_id", *NSLC, "sampling_rate"]],
            "time_min": np.minimum(last, start),
            "time_max": np.maximum(last, start),
            "duration": seconds_since(start, last) - step,
        }
    )
    apart = np.abs(late) > TOUCHING * step + PRECISION
    return table[apart].reset_index(drop=True)


def _in_units(ns: float) -> str:
    """A time (ns) in the largest unit of which it is one or more."""
    units = {"s": 1e9, "ms": 1e6, "us": 1e3}
    unit = next((name for name, size in units.items() if abs(ns) >= size), "ns")
    return f"{ns / units.get(unit, 1.0):+.4g} {unit}"


def warn_between(joined, dim: str) -> None:
    """One warning of the channels that `seis.Spool.concatenate()` along
    ``dim`` left apart as their samples lie between those of others: patches
    that start less than a sampling interval apart."""
    found = []
    for patch in joined:
        if dim == "time" or not {dim, "time"}.issubset(patch.dims):
            continue
        time = patch.get_coord("time")
        if time.dtype.kind == "M" and (grid := time._raw.grid):
            start, num, den, *_ = grid
            found.append((start, num / den, patch))
    found.sort(key=lambda of: of[0])
    together: list[list] = []
    for start, step, patch in found:
        if not together or start - together[-1][0][0] >= step:
            together.append([])
        together[-1].append((start, step, patch))
    off: dict[str, tuple[float, str]] = {}
    for near in together:
        first, interval, _ = max(near, key=lambda of: of[2].shape[of[2].get_axis(dim)])
        within = _bindings.SAME_TIME * interval
        for start, step, patch in near:
            drift = (step - interval) * patch.shape[patch.get_axis("time")]
            late = max(start - first, start - first + drift, key=abs)
            told = abs(late), _in_units(late)
            if abs(drift) > within:
                told = np.inf, f"at {1e9 / step:.9g} Hz"
            if told[0] > within:
                for label in np.asarray(patch.get_array(dim)).tolist():
                    off[label] = max(off.get(label, told), told)
    _warn.warn_events(
        MissingWaveformWarning,
        "in patches of their own, as their samples lie between those of the "
        "others: bring them to the same times before with "
        "interpolate(time=..., method='lanczos')",
        [f"{label} ({how})" for label, (_, how) in off.items()],
        noun="channel(s)",
    )
