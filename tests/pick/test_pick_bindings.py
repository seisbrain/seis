"""The ``aseis._aseis.pick`` bindings: zero copy, validation, fuzzing and
thread-count determinism."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from aseis._aseis import pick as _pick
from aseis._aseis.common import _data_address
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pick_helpers import RATE, onset_signal, three_component
from shared import fresh_value_error, run_with_threads

from aseis.testing import assert_runs_on_aseis_pool

X = onset_signal(0, n=3000, at=2000)
Z, N, E = three_component(1, n=3000, p=1200, s=2000)
R = np.array([RATE])

ENTRIES = {
    "characteristic": lambda **kw: _pick.characteristic([X], R, "recursive", **kw),
    "trigger": lambda **kw: _pick.trigger([X], R, "classic", **kw),
    "trigger_onset": lambda **kw: _pick.trigger_onset([X], R, on=2.0, off=1.0, **kw),
    "filterpicker": lambda **kw: _pick.filterpicker([X], R, **kw),
    "baer": lambda **kw: _pick.baer([X], R, **kw),
    "ar_aic": lambda **kw: _pick.ar_aic([Z], [N], [E], R, **kw),
}


@pytest.mark.parametrize("entry", sorted(ENTRIES))
def test_inputs_are_not_copied(entry):
    out = ENTRIES[entry](_debug_input_addresses=True)
    seen = out[1] if entry == "characteristic" else out["_input_addresses"]
    expected = (
        {"z[0]": Z, "n[0]": N, "e[0]": E} if entry == "ar_aic" else {"traces[0]": X}
    )
    expected["sampling_rate"] = R
    assert seen == {k: _data_address(v) for k, v in expected.items()}
    plain = ENTRIES[entry]()
    assert not isinstance(plain, tuple)
    assert "_input_addresses" not in (plain if isinstance(plain, dict) else {})


def moved(arr: np.ndarray) -> bool:
    return arr.flags.owndata is False and arr.base is not None


@pytest.mark.parametrize("entry", sorted(ENTRIES))
def test_outputs_are_moved(entry):
    kw = {"characteristic": True} if entry in ("filterpicker", "baer") else {}
    out = ENTRIES[entry](**kw)
    if entry == "characteristic":
        assert all(moved(a) for a in out)
        return
    for key, value in out.items():
        arrays = value if key == "characteristic" else [value]
        assert all(moved(a) for a in arrays), key
    stacked = _pick.characteristic([X, X], np.array([RATE, RATE]), "z", stack=True)
    assert stacked.shape == (2, len(X)) and moved(stacked)


def test_aic_and_refine_outputs_are_moved():
    assert moved(_pick.aic([X])[0])
    assert moved(_pick.refine([X], R, np.array([0]), np.array([2050])))


def test_strided_inputs_are_copied_and_give_the_same_results():
    wide = np.repeat(X, 2)[::2]
    assert not wide.flags.c_contiguous
    np.testing.assert_array_equal(
        _pick.characteristic([wide], R, "classic")[0],
        _pick.characteristic([X], R, "classic")[0],
    )
    huge = np.broadcast_to(np.float64(1.0), (1 << 26,))
    with pytest.raises(ValueError, match="strided"):
        _pick.characteristic([huge], R, "classic")
    # Broadcast rates are read in place, and their length is checked
    # before anything is allocated from it.
    both = _pick.characteristic([X, wide], np.broadcast_to(RATE, (2,)), "classic")
    np.testing.assert_array_equal(both[1], _pick.characteristic([X], R, "classic")[0])
    # (In a fresh interpreter: a copy of the rates would abort the process.)
    message = fresh_value_error(
        "import numpy as np\nfrom aseis._aseis import pick\n"
        "rates = np.broadcast_to(100.0, (1 << 40,))\n"
        "pick.characteristic([np.zeros(100)], rates, 'classic')"
    )
    assert message.startswith(f"sampling_rate has {1 << 40} values"), message


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: _pick.characteristic([X], np.array([1.0, 2.0]), "z"), "sampling_rate"),
        (lambda: _pick.characteristic([X.astype(np.float32)], R, "z"), "float64"),
        (lambda: _pick.characteristic("abc", R, "z"), "sequence"),
        (lambda: _pick.characteristic(5, R, "z"), "sequence"),
        (lambda: _pick.characteristic([X], R, "nope"), "unknown method"),
        (lambda: _pick.characteristic([X], R, "z", lta=1.0), "takes no parameter"),
        (lambda: _pick.characteristic([X], R, "classic", sta=20.0), "sta"),
        (lambda: _pick.characteristic([X], np.array([0.0]), "z"), "sampling"),
        (lambda: _pick.characteristic([X], np.array([np.nan]), "z"), "sampling"),
        (
            lambda: _pick.characteristic([X, X[:5]], np.full(2, RATE), "z", stack=True),
            "one length",
        ),
        (lambda: _pick.characteristic([np.array([1.0, np.nan])], R, "z"), "trace 0"),
        (lambda: _pick.filterpicker([X], R, period_ratio=-1), "period_ratio"),
        (lambda: _pick.filterpicker([X], R, period_ratio=1), "period_ratio"),
        (lambda: _pick.filterpicker([X], R, up_window=-1.0), "up_window"),
        (lambda: _pick.trigger([X], R, "z", on=1.0, off=2.0), "off"),
        (lambda: _pick.trigger([X], R, "z", max_length=-1.0), "max_length"),
        (lambda: _pick.trigger_onset([X], R, on=1.0, off=2.0), "off"),
        (lambda: _pick.trigger_onset([X], R, on=np.nan, off=0.0), "on"),
        (
            lambda: _pick.trigger_onset([X], R, on=1.0, off=0.0, max_length=-1.0),
            "max_length",
        ),
        (
            lambda: _pick.trigger_onset([X], np.array([0.0]), on=1.0, off=0.0),
            "sampling",
        ),
        (lambda: _pick.trigger_onset([X, X], R, on=1.0, off=0.0), "sampling_rate"),
        (lambda: _pick.trigger_onset([], R[:0], on="x", off=0.0), "on: expected"),
        (lambda: _pick.trigger_onset([], R[:0], on=1.0, off=2.0), "off"),
        (
            lambda: _pick.trigger_onset([], R[:0], on=1.0, off=0.0, max_length=-1.0),
            "max_length",
        ),
        (lambda: _pick.baer([X], R, min_up=np.inf), "min_up"),
        (lambda: _pick.ar_aic([Z], [N], [E], R, order_p=-1), "order_p"),
        (lambda: _pick.ar_aic([Z], [N, N], [E], R), "n has 2"),
        (lambda: _pick.ar_aic([Z], [N], [], R), "e has 0"),
        (lambda: _pick.ar_aic([Z], [N[:10]], [E], R), "length"),
        (lambda: _pick.ar_aic([Z], [N], [E], R, high=80.0), "high"),
        (lambda: _pick.refine([X], R, np.array([1]), np.array([5])), "trace 1"),
        (lambda: _pick.refine([X], R, np.array([0, 0]), np.array([5])), "index"),
        (
            lambda: _pick.refine([X], R, np.array([0]), np.array([5]), before=-1.0),
            "before",
        ),
        (lambda: _pick.aic([np.array([np.inf])]), "finite"),
    ],
)
def test_invalid_input_raises_value_error(call, match):
    with pytest.raises(ValueError, match=match):
        call()


FUZZ = settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)

values = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True, width=64),
    st.floats(-1e3, 1e3),
)
traces = st.lists(
    st.lists(values, max_size=300).map(lambda v: np.array(v, dtype=np.float64)),
    max_size=3,
)
rates = st.one_of(
    st.sampled_from([1e-300, 1e-6, 1.0, 100.0, 1e6, 1e300, 0.0, -1.0, np.nan, np.inf]),
    st.floats(1e-3, 1e4),
)
windows = st.one_of(st.none(), st.floats(-1.0, 50.0), st.sampled_from([0.0, 1e300]))


def rates_for(data, rate):
    return np.full(len(data), rate)


def check(call):
    """Succeed or raise ValueError; nothing else."""
    try:
        return call()
    except ValueError:
        return None


@FUZZ
@given(
    traces,
    rates,
    st.sampled_from(sorted(_pick.METHODS)),
    windows,
    windows,
    st.booleans(),
)
def test_fuzz_characteristic_and_trigger(data, rate, method, a, b, stack):
    kw = {
        "classic": dict(sta=a, lta=b),
        "recursive": dict(sta=a, lta=b),
        "delayed": dict(sta=a, lta=b),
        "carl": dict(sta=a, lta=b, ratio=a, quiet=b),
        "z": dict(sta=a),
        "filterpicker": dict(filter_window=a, long_window=b, up_window=a),
    }[method]
    r = rates_for(data, rate)
    out = check(lambda: _pick.characteristic(data, r, method, stack=stack, **kw))
    if out is not None and not stack:
        assert [len(c) for c in out] == [len(d) for d in data]
    check(lambda: _pick.trigger(data, r, method, max_length=a, **kw))
    on, off = (b, a) if a is not None and b is not None else (1.0, 0.5)
    trig = check(
        lambda: _pick.trigger_onset(
            data, r, on=on, off=off, max_length=a, delete_long=stack
        )
    )
    if trig is not None:
        assert ((trig["on"] <= trig["off"]) & (trig["on"] >= 0)).all()


@FUZZ
@given(traces, rates, windows, windows, st.booleans(), st.integers(-3, 70))
def test_fuzz_filterpicker(data, rate, a, b, legacy, ratio):
    out = check(
        lambda: _pick.filterpicker(
            data,
            rates_for(data, rate),
            filter_window=a,
            long_window=b,
            up_window=a,
            period_ratio=ratio,
            legacy_filterpicker110=legacy,
            characteristic=True,
        )
    )
    if out is not None:
        assert (out["index"] <= out["trigger"]).all()


@FUZZ
@given(traces, rates, windows, windows, st.floats(-1, 20), st.floats(-1, 20))
def test_fuzz_baer(data, rate, a, b, thr1, thr2):
    check(
        lambda: _pick.baer(
            data,
            rates_for(data, rate),
            max_down=a,
            min_up=b,
            noise_window=a,
            amplitude_window=b,
            trigger_threshold=thr1,
            update_threshold=thr2,
            characteristic=True,
        )
    )


@FUZZ
@given(
    st.lists(values, min_size=0, max_size=400),
    rates,
    windows,
    windows,
    st.integers(-1, 12),
    st.booleans(),
    st.floats(0.0, 60.0),
)
def test_fuzz_ar_aic(v, rate, a, b, order, legacy, high):
    z = np.array(v, dtype=np.float64)
    n, e = z[::-1].copy(), np.roll(z, 3)
    check(
        lambda: _pick.ar_aic(
            [z],
            [n],
            [e],
            np.array([rate]),
            lta_p=b,
            sta_p=a,
            lta_s=b,
            sta_s=a,
            window_p=a,
            window_s=b,
            order_p=order,
            order_s=order,
            high=high,
            legacy_obspy=legacy,
        )
    )


@FUZZ
@given(traces, rates, st.lists(st.integers(-5, 400), max_size=5), windows, windows)
def test_fuzz_aic_and_refine(data, rate, index, a, b):
    check(lambda: _pick.aic(data))
    if data:
        idx = np.array(index, dtype=np.int64)
        tr = np.zeros(len(idx), dtype=np.int64)
        out = check(
            lambda: _pick.refine(
                data, rates_for(data, rate), tr, idx, before=a, after=b
            )
        )
        if out is not None:
            assert ((out == -1) | (out >= 0)).all()


SCRIPT = """
import pickle, sys
import numpy as np
from pick_helpers import onset_signal, three_component
from aseis._aseis import pick as p
xs = [onset_signal(s, n=8000, at=3000 + 100 * s) for s in range(12)]
r = np.full(12, 100.0)
out = [p.characteristic(xs, r, m) for m in p.METHODS]
out.append(p.trigger(xs, r, "recursive"))
out.append(p.trigger_onset(out[1], r, on=2.0, off=1.0))
out.append(p.filterpicker(xs, r, characteristic=True))
out.append(p.baer(xs, r))
comps = [three_component(s, n=4000, p=1500, s=2500) for s in range(6)]
out.append(p.ar_aic(*[[c[i] for c in comps] for i in range(3)], np.full(6, 100.0)))
out.append(p.refine(xs, r, np.arange(12), np.full(12, 3050)))
sys.stdout.buffer.write(pickle.dumps(out))
"""


def flatten(obj):
    if isinstance(obj, dict):
        return [v for k in sorted(obj) for v in flatten(obj[k])]
    if isinstance(obj, list):
        return [v for x in obj for v in flatten(x)]
    return [obj]


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[here])
    assert len(flatten(one)) > 50


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_aseis_pool():
    assert_runs_on_aseis_pool(
        "import numpy as np\n"
        "import aseis.pick as ap\n"
        "x = np.random.default_rng(0).normal(size=(8, 5000))\n"
        "ap.characteristic_arrays(x, 100.0, 'classic')\n"
        "ap.filterpicker_arrays(x, 100.0)\n"
        "ap.baer_arrays(x, 100.0)\n"
        "ap.ar_aic_arrays(x, x[::-1], x * 2, 100.0)\n"
        "ap.trigger_arrays(x, 100.0)\n"
        "ap.trigger_onset_arrays(x, 100.0, on=1.0, off=0.5)\n"
        "ap.refine_arrays(x, 100.0, [100] * 8, trace=list(range(8)))\n"
        "ap.polarity_arrays(x, 100.0, [2000.0] * 8, trace=list(range(8)))\n",
        threads=3,
    )


@pytest.mark.parametrize("scale", [2.0**-1000, 2.0**900])
def test_huge_and_tiny_data_give_the_same_results(scale):
    """Scale-invariant functions and pickers are exact for any scale."""
    for method in ("classic", "recursive", "delayed", "z", "filterpicker"):
        np.testing.assert_array_equal(
            _pick.characteristic([X * scale], R, method)[0],
            _pick.characteristic([X], R, method)[0],
            err_msg=method,
        )
    for picker in (_pick.filterpicker, _pick.baer):
        a, b = picker([X * scale], R), picker([X], R)
        np.testing.assert_array_equal(a["index"], b["index"])
        assert len(a["index"]) > 0
