"""Hypothesis fuzzing of the table converters, Arrow interop, and speed bounds."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest
from _timing import best_time
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from obspy import UTCDateTime
from obspy.core import event as ev

from aseis.core import schema
from aseis.core import tables as T
from aseis.core import warnings as aw


class Draws:
    """
    The choices of the fuzz case builder: from hypothesis (``draw``) for the
    robustness property, or from a seeded numpy ``rng`` for the statistics
    test, whose sample must not depend on hypothesis's example sequence
    (which mixes in constants from local modules, so it differs between an
    editable install and a wheel, and with the modules imported).
    """

    def __init__(self, draw=None, rng=None):
        self.draw, self.rng = draw, rng

    def integer(self, lo: int, hi: int) -> int:
        if self.draw is not None:
            return self.draw(st.integers(lo, hi))
        return int(self.rng.integers(lo, hi, endpoint=True))

    def choice(self, items):
        if self.draw is not None:
            return self.draw(st.sampled_from(items))
        return items[int(self.rng.integers(len(items)))]

    def real(self, lo: float, hi: float) -> float:
        if self.draw is not None:
            return self.draw(st.floats(lo, hi))
        return float(self.rng.uniform(lo, hi))

    def odd_float(self) -> float:
        """Any float but an infinity: NaN, signed zeros, extremes..."""
        if self.draw is not None:
            return self.draw(st.floats(allow_nan=True, allow_infinity=False))
        special = [np.nan, 0.0, -0.0, 5e-324, -1.7e308, 1.7e308]
        return self.choice([*special, self.real(-1e3, 1e3)])

    def text(self, max_size: int) -> str:
        if self.draw is not None:
            return self.draw(st.text(max_size=max_size))
        n = self.integer(0, max_size)
        # ASCII mostly; sometimes NUL, Latin-1, CJK or astral characters.
        ranges = [(0x20, 0x7E)] * 4 + [(0, 0), (0xA0, 0xFF), (0x4E00, 0x4E80)]
        ranges.append((0x1F600, 0x1F64F))
        return "".join(chr(self.integer(*self.choice(ranges))) for _ in range(n))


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


def _round_trip(frame, output) -> bool:
    """Check one frame; True when it reached the converters with a time."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", aw.AseisWarning)
            t = T.to_tables({"picks": frame})
    except (TypeError, ValueError):
        return False
    _check_round_trip(t, output)
    return bool(t.picks["time"].notna().any())


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(pick_frames(), st.sampled_from(["pydantic", "obspy"]))
def test_fuzz_converters(frame, output):
    _round_trip(frame, output)


#: The seed of the statistics test's sample.
SAMPLE_SEED = 20261214


def test_fuzz_reaches_times():
    """
    Share of 100 fuzz cases (from a seeded generator, through the same
    case builder as the hypothesis property, so the sample does not depend
    on hypothesis or the install) that convert picks with at least one
    time: measured 0.92 (0.85 to 0.93 for seeds 1 to 4); must stay above
    0.7.
    """
    d = Draws(rng=np.random.default_rng(SAMPLE_SEED))
    reached = [
        _round_trip(build_pick_frame(d), d.choice(["pydantic", "obspy"]))
        for _ in range(100)
    ]
    share = sum(reached) / len(reached)
    assert share > 0.7, share


def _check_round_trip(t, output):
    assert list(t.picks.columns) == list(schema.PICK_SCHEMA)
    back = T.to_tables(T.from_tables(t, output))
    cols = [c for c, k in schema.PICK_SCHEMA.items() if k != "time"]
    pd.testing.assert_frame_equal(
        t.picks[cols].sort_values("resource_id").reset_index(drop=True),
        back.picks[cols].sort_values("resource_id").reset_index(drop=True),
    )
    a = t.picks.sort_values("resource_id")["time"].to_numpy()
    b = back.picks.sort_values("resource_id")["time"].to_numpy()
    assert (np.isnat(a) == np.isnat(b)).all()
    ok = ~np.isnat(a)
    assert np.all(np.abs((a[ok] - b[ok]).astype(np.int64)) <= 500)


def _bench_tables(n_events: int, n_picks: int) -> T.EventTables:
    rng = np.random.default_rng(0)
    eids = np.repeat([f"smi:local/e/{i}" for i in range(n_events)], n_picks)
    picks = pd.DataFrame(
        {
            "event_id": eids,
            "time": np.datetime64("2024-01-01", "ns")
            + rng.integers(0, 10**15, len(eids)).astype("timedelta64[ns]"),
            "network": "XX",
            "station": np.tile([f"S{k:03d}" for k in range(n_picks)], n_events),
            "channel": "HHZ",
            "phase_hint": np.tile(["P", "S"], len(eids) // 2),
            "time_uncertainty": 0.01,
        }
    ).rename(columns={"time_uncertainty": "uncertainty"})
    origins = pd.DataFrame(
        {
            "event_id": [f"smi:local/e/{i}" for i in range(n_events)],
            "time": np.datetime64("2024-01-01", "ns"),
            "latitude": rng.uniform(-10, 10, n_events),
            "longitude": rng.uniform(-10, 10, n_events),
            "depth": 5000.0,
        }
    )
    return T.to_tables({"picks": picks, "origins": origins})


def _unit() -> float:
    """
    The time unit of the speed tests below: building 6400 bare ObsPy
    Picks in a loop (per-object Python work, the cost a regression to
    per-value work would add), measured in the same process so the
    machine's speed and load cancel.
    """

    def bare():
        wid = ev.WaveformStreamID("XX", "S")
        return [ev.Pick(time=UTCDateTime(0), waveform_id=wid) for _ in range(6400)]

    return best_time(bare, rounds=3)


@pytest.mark.parametrize("output", ["pydantic", "obspy"])
def test_speed(output):
    """
    Building and reading 200 events x 32 picks, in units of building 6400
    bare ObsPy Picks (:func:`_unit`): measured build 0.23 (pydantic) and
    0.62 (ObsPy), read 0.07 to 0.08; 0.33, 0.74 and 0.12 under coverage.
    The bounds are about 3 times those, so they catch a regression to
    per-value work, not noise.
    Validation and deep copies are too cheap on these sparse objects for a
    time bound to catch; test_no_validation_or_deepcopy pins them.
    """
    t = _bench_tables(200, 32)
    obj = T.from_tables(t, output)
    assert len(T.to_tables(obj).picks) == 6400
    unit = _unit()
    build = best_time(lambda: T.from_tables(t, output), rounds=3) / unit
    read = best_time(lambda: T.to_tables(obj), rounds=3) / unit
    assert read < 0.4, read
    assert build < (1.0 if output == "pydantic" else 2.5), build


def test_no_validation_or_deepcopy(monkeypatch):
    """
    Building objects from tables, and converting a catalog to the other
    kind, never validates, inits or deep-copies (pydantic's model_copy binds
    its own deepcopy, so that is patched too), on fully populated tables.
    """
    import copy

    import pydantic
    import pydantic.main
    from _rich import rich_catalog
    from obsplus.events import schema as sc
    from obspy.core import event as ev

    def forbidden(*args, **kwargs):
        raise AssertionError("per-object validation or copy")

    rich = rich_catalog(3)
    t = T.to_tables(rich)
    obspy_cat = T.from_tables(t, "obspy")
    obspy_t = T.to_tables(obspy_cat)
    origins = T.new_rows(
        "origins", "p", event_id=t.events["event_id"].iloc[:1], time=[0.0]
    )
    monkeypatch.setattr(copy, "deepcopy", forbidden)
    monkeypatch.setattr(pydantic.main, "deepcopy", forbidden)
    monkeypatch.setattr(pydantic.BaseModel, "__deepcopy__", forbidden, raising=False)
    monkeypatch.setattr(sc._ObsPyModel, "__init__", forbidden)
    monkeypatch.setattr(sc._ObsPyModel, "model_validate", classmethod(forbidden))
    for name in dir(ev):
        cls = getattr(ev, name)
        # (ObsPy's Catalog makes its own empty CreationInfo, once a call.)
        if (
            isinstance(cls, type)
            and hasattr(cls, "_properties")
            and cls is not ev.CreationInfo
        ):
            monkeypatch.setattr(cls, "__init__", forbidden)
    assert len(T.from_tables(t, "pydantic").events) == 3
    assert len(T.from_tables(t, "obspy").events) == 3
    results = {"origins": origins}
    out = T.output_results(rich, t, results, output="obspy")
    assert len(out.events[0].origins) == len(rich.events[0].origins) + 1
    out = T.output_results(obspy_cat, obspy_t, results, output="pydantic")
    assert len(out.events[0].origins) == len(obspy_cat.events[0].origins) + 1


def test_pick_table_speed():
    """
    pick_table on 200 ObsPy events x 32 picks in units of building 6400
    bare ObsPy Picks (:func:`_unit`): measured 0.12 (0.19 under coverage);
    the bound is about 3 times that, so it catches a regression to
    per-value work, not noise.
    """
    from aseis.core.events import pick_table

    cat = T.from_tables(_bench_tables(200, 32), "obspy")
    assert len(pick_table(cat)) == 6400
    cost = best_time(lambda: pick_table(cat), rounds=3) / _unit()
    assert cost < 0.6, cost
