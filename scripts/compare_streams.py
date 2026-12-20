"""Each step of `seis.Stream` against the same step of a spool, on real files.

`python scripts/compare_streams.py FILE...` prints the largest difference of each
step, relative to the largest sample, and whether the files join to the same
records. It goes with `seis.Stream`: the commit that removes the streams removes it.
"""

import sys
from pathlib import Path

import numpy as np
import obspy

import seis
from seis import waveform as wf

#: The step of a spool, that of a stream, and the samples left out at each end.
STEPS = {
    "detrend": (lambda p: p.detrend("time"), lambda s: s.detrend("linear"), 0),
    "demean": (lambda p: p.demean("time"), lambda s: s.detrend("demean"), 0),
    "band-pass": (
        lambda p: p.demean("time").pass_filter(time=(1.0, 8.0), zerophase=False),
        lambda s: s.detrend("demean").filter("bandpass", freqmin=1.0, freqmax=8.0),
        0,
    ),
    "high-pass": (
        lambda p: p.pass_filter(time=(2.0, None), zerophase=False),
        lambda s: s.filter("highpass", freq=2.0),
        0,
    ),
    "integrate": (
        lambda p: p.demean("time").integrate("time"),
        lambda s: s.detrend("demean").integrate(),
        0,
    ),
    "differentiate, inner": (
        lambda p: p.differentiate("time"),
        lambda s: s.differentiate(),
        1,
    ),
    "normalize": (
        lambda p: p.demean("time").normalize("time", norm="max"),
        lambda s: s.detrend("demean").normalize(),
        0,
    ),
    "taper 5 %": (
        lambda p: p.demean("time").taper(time=0.05),
        lambda s: s.detrend("demean").taper(0.05),
        0,
    ),
}


def usable(trace) -> bool:
    """Neither short, nor constant, nor below the rate the band-pass needs."""
    return len(trace) > 40 and trace.data.std() > 0 and trace.stats.sampling_rate > 17


def in_parts(stream, most=3_000_000):
    """The stream in streams of at most ``most`` samples."""
    part, size = obspy.Stream(), 0
    for trace in stream:
        if part and size + len(trace) > most:
            yield part
            part, size = obspy.Stream(), 0
        part.append(trace)
        size += len(trace)
    if part:
        yield part


def key(trace):
    return trace.id, trace.stats.starttime.ns, len(trace)


def main(files) -> None:
    worst = dict.fromkeys(STEPS, 0.0)
    records = samples = 0
    for file in map(Path, files):
        plain = obspy.read(file)
        used = [trace for trace in plain if usable(trace)]
        records += len(used)
        samples += sum(map(len, used))
        for part in in_parts(used):
            old, new = wf.from_obspy(part), seis.Spool.from_obspy(part)
            for name, (ours, theirs, ends) in STEPS.items():
                for patch, trace in zip(ours(new), theirs(old), strict=True):
                    inner = slice(ends, len(trace) - ends)
                    x, y = patch.data[0][inner], trace.data[inner]
                    worst[name] = max(
                        worst[name], np.abs(x - y).max() / np.abs(y).max()
                    )
        old = sorted(wf.from_obspy(plain).merge(-1), key=key)
        new = sorted(seis.spool(file).chunk(time=None).to_obspy(), key=key)
        same = len(old) == len(new) and all(
            key(a) == key(b) and np.array_equal(a.data, b.data)
            for a, b in zip(old, new, strict=True)
        )
        print(f"{file.name}: merge {len(old)}, chunk {len(new)}, the same: {same}")
    print(f"{records} records, {samples} samples")
    for name, value in worst.items():
        print(f"{name}: {value:.1e}")


if __name__ == "__main__":
    main(sys.argv[1:])
