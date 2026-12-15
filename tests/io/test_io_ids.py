"""Event numbers for integer-id formats (aseis.io._ids)."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from aseis.io._ids import event_numbers


def test_integer_ids_keep_their_number():
    got = event_numbers(["12", "smi:a", "3", "007", "smi:a", "+1", "0"])
    assert got == {"12": 12, "smi:a": 13, "3": 3, "007": 14, "+1": 15, "0": 0}
    assert event_numbers([]) == {}
    assert event_numbers(["a", "b"]) == {"a": 1, "b": 2}


def test_limits_and_types():
    assert event_numbers(["999", "x"], max_number=1000) == {"999": 999, "x": 1000}
    # a number past the limit is numbered like any text id
    assert event_numbers(["5000", "1"], max_number=10) == {"1": 1, "5000": 2}
    with pytest.raises(ValueError, match="past the largest"):
        event_numbers(["10", "x"], max_number=10)
    with pytest.raises(TypeError, match="text"):
        event_numbers([1])


@given(st.lists(st.one_of(st.integers(0, 50).map(str), st.text(max_size=4))))
def test_numbers_are_unique_and_keep_integers(ids):
    got = event_numbers(ids)
    assert set(got) == set(ids)
    assert len(set(got.values())) == len(got)
    for i, n in got.items():
        if i.isdecimal() and str(int(i)) == i:
            assert n == int(i)
