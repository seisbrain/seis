"""
Columns of tables whose missing values are written in the ways pandas has:
NaN, None and the ``pd.NA`` of its nullable and Arrow types. All mean the same.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from seis.core import tables as T
from seis.core._checks import floats

#: Column types that hold a missing number, by name.
NUMBERS = {
    "None": object,
    "Float64": "Float64",
    "Int64": "Int64",
    "arrow float": pd.ArrowDtype(pa.float64()),
    "arrow int": pd.ArrowDtype(pa.int64()),
    "NA": object,
}
FLAGS = NUMBERS | {"boolean": "boolean", "arrow bool": pd.ArrowDtype(pa.bool_())}


def column(values, kind) -> pd.Series:
    """``values`` (None where missing) as a column of the type ``kind``."""
    if kind == "NA":
        values = [pd.NA if v is None else v for v in values]
    return pd.Series(values, dtype=FLAGS[kind])


@pytest.mark.parametrize("kind", NUMBERS)
def test_floats(kind):
    np.testing.assert_array_equal(floats(column([1, None], kind)), [1.0, np.nan])
    np.testing.assert_array_equal(floats(column([None], kind)), [np.nan])


@pytest.mark.parametrize("kind", FLAGS)
@pytest.mark.parametrize("name", ["origins", "magnitudes", "focal_mechanisms"])
def test_a_missing_flag_is_false(name, kind):
    rows = pd.DataFrame({"event_id": ["a", "a"], "resource_id": ["x", "y"]})
    for flags, want in (([1, None], [True, False]), ([None, None], [False, False])):
        given = rows.assign(preferred=column(flags, kind))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            table = getattr(T.to_tables({name: given}), name)
        assert table["preferred"].tolist() == want


def test_a_missing_flag_as_nan_is_quiet():
    rows = pd.DataFrame({"event_id": ["a", "a"], "mag": [1.0, 2.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tables = T.to_tables({"magnitudes": rows.assign(preferred=[1.0, np.nan])})
    assert tables.magnitudes["preferred"].tolist() == [True, False]
