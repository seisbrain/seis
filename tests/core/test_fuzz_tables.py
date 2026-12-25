"""Hypothesis fuzzing of the table converters."""

from __future__ import annotations

import datetime as dt
import warnings

import pandas as pd
import shared
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from seis.core import _schema as schema
from seis.core import tables as T
from seis.warnings import SeisWarning


class Draws(shared.Draws):
    """:class:`shared.Draws` with odd floats and text."""

    def odd_float(self) -> float:
        """Any float but an infinity: NaN, signed zeros, extremes..."""
        return self.draw(st.floats(allow_nan=True, allow_infinity=False))

    def text(self, max_size: int) -> str:
        return self.draw(st.text(max_size=max_size))


def _optional_text(d: Draws, max_size: int = 8):
    return d.choice([None, "", d.text(max_size)])


def _optional_float(d: Draws):
    return d.choice([None, d.odd_float()])


#: The epoch, and the datetime64[ns] range (1677-09-21 to 2262-04-11).
_EPOCH = dt.datetime(1970, 1, 1)


def _time(d: Draws):
    """
    Mostly times inside the datetime64[ns] range, so the conversions run:
    epoch seconds, or a Timestamp (microseconds) from 1700 to 2250;
    sometimes one from 2300 on (the event is left out), or none.
    """
    kind = d.choice(["none", "seconds", "inside", "beyond"])
    if kind == "none":
        return None
    if kind == "seconds":
        return d.real(-5e9, 5e9)
    lo, hi = (1700, 2250) if kind == "inside" else (2300, 9999)
    seconds = d.real(
        (dt.datetime(lo, 1, 1) - _EPOCH).total_seconds(),
        (dt.datetime(hi, 1, 1) - _EPOCH).total_seconds(),
    )
    return pd.Timestamp(_EPOCH + dt.timedelta(seconds=round(seconds, 6)))


def build_pick_frame(d: Draws) -> pd.DataFrame:
    """Valid pick frames (event ids and times always given) with optional,
    sometimes odd, other columns."""
    n = d.integer(1, 12)
    polarities = ["positive", "negative", "", None]
    cols = {
        "event_id": [d.choice(["e1", "e2", "e3"]) for _ in range(n)],
        "time": [_time(d) for _ in range(n)],
        "station": [_optional_text(d) for _ in range(n)],
        "phase_hint": [_optional_text(d) for _ in range(n)],
        "polarity": [d.choice(polarities) for _ in range(n)],
        "backazimuth": [_optional_float(d) for _ in range(n)],
        "comments": [[d.text(5) for _ in range(d.integer(0, 2))] for _ in range(n)],
    }
    keep = {"event_id", "time"}
    keep |= {k for k in sorted(set(cols) - keep) if d.choice([False, True])}
    return pd.DataFrame({k: v for k, v in cols.items() if k in keep})


@st.composite
def pick_frames(draw):
    return build_pick_frame(Draws(draw=draw))


def _round_trip(frame) -> None:
    """Check one frame."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SeisWarning)
            t = T.to_tables({"picks": frame})
    except (TypeError, ValueError):
        return
    _check_round_trip(t)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(pick_frames())
def test_fuzz_converters(frame):
    _round_trip(frame)


def _check_round_trip(t):
    assert list(t.picks.columns) == list(schema.PICK_SCHEMA)
    a, b = (
        x.picks.sort_values("resource_id").reset_index(drop=True)
        for x in (t, T.to_tables(T.to_catalog(t)))
    )
    pd.testing.assert_frame_equal(a, b)
