"""
Differential tests of the statistic of `seis.detect` against EQcorrscan 0.5.2
(``tests/detect/detect_helpers.py``), on a made-up swarm.

* The subspace detector of the same waveforms: the same detections at the same
  samples, with statistics to 5e-5. EQcorrscan counts the mean of a channel as
  a part of its energy and seis does not, which in records without low
  frequencies is as much, and it gives single precision.
* The matched filter: the squared correlation coefficients of one channel are
  the statistic of a detector of one event, to 1e-6 (single precision).
"""

from __future__ import annotations

import dataclasses

import detect_helpers as dh
import numpy as np
from shared import EQCORRSCAN, requires_reference

from seis import detect
from seis.detect._detectors import noise_table
from seis.detect._law import Law

pytestmark = requires_reference(EQCORRSCAN)


def test_statistic_and_detections_match_eqcorrscan():
    ex, records, _ = dh.swarm(n_hidden=60, n_stations=1, duration=6 * 3600.0)
    detectors = detect.make_detectors(ex.catalog, records, **dh.WINDOW, min_cc=0.3)
    basis, windows = detectors.bases[0], detectors.waveforms[0]
    assert basis.shape == (6, 3, 360) and windows.shape == (8, 3, 360)
    record = np.array(records[0].data)[::-1]  # (E, N, Z)
    threshold, every = 0.12, 97
    theirs = dh.eqcorrscan(
        record,
        basis,
        windows,
        rate=dh.RATE,
        threshold=threshold,
        apart=2.0,
        every=every,
    )
    c = detect.statistic_arrays(record, basis)
    np.testing.assert_allclose(theirs["statistic"], c[theirs["index"]], atol=5e-5)
    # seis's own detections, but for those next to a better one.
    law = Law(10.0, len(basis) / 2, 150.0 - len(basis) / 2)
    rate = np.exp(law.log_rate(threshold))
    ready = dataclasses.replace(
        detectors,
        table=detectors.table.assign(threshold=threshold, false_alarm_rate=rate),
        noise=noise_table({(0, "ENZ"): law}),
    )
    ours = detect.scan(records, ready)
    index = (ours["time"] - records[0].get_array("time")[0]).dt.total_seconds()
    index = np.rint(index * dh.RATE).astype(int) - 40
    assert len(ours) > 50
    assert np.isin(index, theirs["index"]).mean() > 0.95
    for channel in range(3):
        for event in range(8):
            one = windows[event : event + 1, channel : channel + 1]
            c = detect.statistic_arrays(record[channel], one / np.linalg.norm(one))
            cc = theirs["cc"][channel, event]
            np.testing.assert_allclose(cc**2, c[::every], atol=1e-6)
