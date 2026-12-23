"""EQcorrscan (LGPL-3) in an environment and a process of its own."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

#: The environment variable naming the Python that has EQcorrscan.
EQCORRSCAN_VARIABLE = "SEIS_EQCORRSCAN_PYTHON"

#: Its subspace detector is given the waveforms of one of seis's and a record
#: that `subspace.multi` has made of the three channels, and its matched filter
#: is called by the function on arrays, as the one on streams does not run with
#: the times of ObsPy 1.5.
_EQCORRSCAN = """
import logging
import sys
import time

import numpy as np
from eqcorrscan.core import subspace
from eqcorrscan.utils import correlate
from obspy import Stream, Trace, UTCDateTime

logging.disable(logging.CRITICAL)
folder, rate, threshold, apart = sys.argv[1], *map(float, sys.argv[2:])
given = np.load(folder + "/in.npz")
record, basis, templates = (given[n] for n in ("record", "basis", "templates"))


def stream(data):
    header = {"network": "XX", "station": "S", "sampling_rate": rate}
    header["starttime"] = UTCDateTime(0)
    return Stream(
        Trace(np.ascontiguousarray(x), {**header, "channel": "HH" + c})
        for x, c in zip(data, "ENZ")
    )


detector = subspace.Detector(
    name="d",
    sampling_rate=rate,
    multiplex=True,
    stachans=[("S", "HH" + c) for c in "ENZ"],
    data=[basis.transpose(2, 1, 0).reshape(-1, len(basis))],
    dimension=len(basis),
)
one = stream([subspace.multi(stream(record))])
begin = time.perf_counter()
found = detector.detect(one, threshold, apart, process=False, cores=1)
seconds = [time.perf_counter() - begin]
begin = time.perf_counter()
cc = [
    correlate.fftw_normxcorr(w.astype("f4"), x.astype("f4"), [0] * len(w))[0]
    for w, x in zip(templates.swapaxes(0, 1), record)
]
seconds.append(time.perf_counter() - begin)
np.savez(
    folder + "/out.npz",
    index=[round(d.detect_time.timestamp * rate) for d in found],
    statistic=[d.detect_val for d in found],
    cc=np.array(cc)[..., :: int(given["every"])],
    seconds=seconds,
)
"""


def eqcorrscan(record, basis, templates, *, rate, threshold, apart, every=1):
    """
    Run EQcorrscan on a ``record`` of three channels: ``index`` and
    ``statistic`` of the detections of the subspace detector with ``basis``
    (dimension, channel, sample), at least ``apart`` seconds from each other;
    ``cc``, the correlation of each channel (the first axis) with the
    ``templates`` (event, channel, sample) at one in ``every`` places; and the
    ``seconds`` that each of the two took on one thread.
    """
    with tempfile.TemporaryDirectory(prefix="seis-eqcorrscan-") as tmp:
        np.savez(
            Path(tmp) / "in.npz",
            record=record,
            basis=basis,
            templates=templates,
            every=every,
        )
        python = os.environ[EQCORRSCAN_VARIABLE]
        options = [tmp, str(rate), str(threshold), str(apart)]
        command = [python, "-c", _EQCORRSCAN, *options]
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        run = subprocess.run(command, capture_output=True, text=True, env=env)
        if run.returncode:
            raise RuntimeError(f"EQcorrscan failed:\n{run.stderr[-3000:]}")
        with np.load(Path(tmp) / "out.npz") as arrays:
            return {name: arrays[name] for name in arrays.files}
