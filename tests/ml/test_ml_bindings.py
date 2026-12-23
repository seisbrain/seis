"""The ``seis._seis.ml`` bindings (the deep-learning pickers' engine): zero
copy, validation, fuzzing and thread-count determinism. Networks get random
weights: no trained weight is used here."""

from __future__ import annotations

import contextlib
import functools
import os
import sys

import numpy as np
import pyarrow as pa
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import ml as _ml
from seis._seis.common import _data_address
from seis._seis.common import _testing as testing
from shared import run_with_threads

from seis.test import assert_runs_on_seis_pool

T0 = 1_600_000_000 * 10**9


def weights(template: str, seed: int = 0):
    """Random weights for every slot of `template` (variances positive)."""
    rng = np.random.default_rng(seed)
    slots = _ml.template_slots(template)
    arrays = []
    for name, shape in zip(slots["name"], slots["shape"], strict=True):
        if name.endswith("running_var"):
            arrays.append(rng.uniform(0.5, 1.5, shape).astype(np.float32))
        else:
            arrays.append((0.1 * rng.standard_normal(shape)).astype(np.float32))
    return slots["name"], arrays


NET = _ml.Network("phasenet", *weights("phasenet"))

#: PhaseNet's model settings as the Python layer passes them.
SPEC = dict(
    component_order="ZNE",
    in_samples=3001,
    model_sampling_rate=100.0,
    norm="std",
    norm_axes="channel",
    taper=False,
    filter=None,
    overlap=1500.0,
    blinding=(250, 250),
    stacking="avg",
    strict=False,
    flexible_horizontal_components=True,
    zerophase_resample=True,
    batch_size=8,
)


def stream(n=6000, rate=100.0, seed=1, start=T0):
    """Three components of one station: arrays and their columns."""
    rng = np.random.default_rng(seed)
    data = [rng.standard_normal(n) for _ in range(3)]
    return dict(
        traces=data,
        sampling_rate=np.full(3, rate),
        start=np.full(3, start, dtype=np.int64),
        trace_network=pa.array(["XX"] * 3, pa.large_string()),
        trace_station=pa.array(["A"] * 3, pa.large_string()),
        trace_location=pa.array([""] * 3, pa.large_string()),
        trace_channel=pa.array(["HHZ", "HHN", "HHE"], pa.large_string()),
        dtype=np.full(3, 12, dtype=np.int64),
        calib=np.ones(3),
    )


def annotate(**changes):
    args = {**stream(), **SPEC, **changes}
    return _ml.annotate(NET, **args)


def moved(arr: np.ndarray) -> bool:
    return arr.flags.owndata is False and arr.base is not None


def test_templates_and_network():
    assert _ml.templates() == [
        "phasenet",
        "eqtransformer",
        "eqtransformer_conservative",
        "eqtransformer_nonconservative",
    ]
    slots = _ml.template_slots("eqtransformer_conservative")
    assert len(slots["name"]) == len(slots["shape"]) > 200
    assert all(isinstance(s, tuple) for s in slots["shape"])
    assert (NET.channels, NET.samples, NET.classes) == (3, 3001, 3)
    eqt = _ml.Network("eqtransformer", *weights("eqtransformer"))
    assert (eqt.channels, eqt.samples, eqt.classes) == (3, 6000, 3)


def test_network_checks_its_weights():
    names, arrays = weights("phasenet")
    with pytest.raises(ValueError, match="unknown template"):
        _ml.Network("gpd", names, arrays)
    with pytest.raises(ValueError, match="names but"):
        _ml.Network("phasenet", names[:-1], arrays)
    with pytest.raises(ValueError, match="needs"):
        _ml.Network("phasenet", names[:-1], arrays[:-1])
    with pytest.raises(ValueError, match="shape"):
        _ml.Network("phasenet", names, [arrays[0][..., :1], *arrays[1:]])
    with pytest.raises(ValueError, match=r"float32|dtype"):
        _ml.Network("phasenet", names, [arrays[0].astype(np.float64), *arrays[1:]])
    with pytest.raises(ValueError, match="sequence of arrays"):
        _ml.Network("phasenet", names, "arrays")
    with pytest.raises(ValueError, match="sequence of arrays"):
        _ml.Network("phasenet", names, 3)
    # Arrays in Fortran order are read in logical order.
    fortran = [np.asfortranarray(a) for a in arrays]
    again = _ml.Network("phasenet", names, fortran)
    x = np.random.default_rng(2).standard_normal((2, 3, 3001)).astype(np.float32)
    kw = dict(component_order="ZNE", norm="std", norm_axes="channel", taper=False)
    np.testing.assert_array_equal(
        _ml.predict(again, x, **kw)["prediction"],
        _ml.predict(NET, x, **kw)["prediction"],
    )


def test_annotate_returns_columns_and_moved_arrays():
    out = annotate()
    assert out["label"].tolist() == [0, 1, 2]
    assert out["start"].tolist() == [T0 + 2_500_000_000] * 3
    assert out["sampling_rate"].tolist() == [100.0] * 3
    assert out["network"].to_pylist() == ["XX"] * 3
    assert out["station"].to_pylist() == ["A"] * 3
    assert out["location"].to_pylist() == [""] * 3
    assert all(len(d) == 6000 - 500 and d.dtype == np.float32 for d in out["data"])
    for key in ("label", "start", "sampling_rate"):
        assert moved(out[key]), key
    assert all(moved(d) for d in out["data"])
    assert out["short_fragments"] is False and out["both_horizontals"] == []
    # PhaseNet's softmax: the classes sum to one.
    np.testing.assert_allclose(sum(out["data"]), 1.0, atol=1e-5)
    # The text columns are built in the release that runs the network.
    before = testing._releases()
    annotate()
    assert testing._releases() - before == 1


def address(a: np.ndarray) -> int:
    """The address of an array's first element, of any type
    (``_data_address`` takes float64, int64 and bool only)."""
    return a.__array_interface__["data"][0]


def test_huge_batch_sizes_hold_only_the_windows_there_are():
    out = annotate(batch_size=2**63 - 1)
    np.testing.assert_array_equal(
        np.concatenate(out["data"]), np.concatenate(annotate()["data"])
    )


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
@pytest.mark.parametrize("longest", [10**9, 4000])
def test_a_record_within_another_of_short_samples(order, longest):
    """The second record starts in the microsecond of the first and ends
    earlier: it adds nothing."""
    x = np.random.default_rng(0).standard_normal(6001)
    traces, start = [x, x[1:3002]], [T0, T0 + 250]

    def of(*which):
        n = len(which)
        columns = dict(
            sampling_rate=np.full(n, 4e6),
            start=np.array([start[k] for k in which], dtype=np.int64),
            trace_network=["XX"] * n,
            trace_station=["A"] * n,
            trace_location=[""] * n,
            trace_channel=["HHZ"] * n,
            dtype=np.full(n, 12, dtype=np.int64),
        )
        spec = {**SPEC, "model_sampling_rate": 4e6}
        data = [traces[k] for k in which]
        out = _ml.annotate(NET, data, calib=np.ones(n), **columns, **spec)
        found = _ml.pick(
            NET,
            lambda k, a, m, _: [
                data[i][b : b + c] for i, b, c in zip(k, a, m, strict=True)
            ],
            npts=np.array([len(d) for d in data], dtype=np.int64),
            rules=[(0, 0.34, "pick"), (1, 0.34, "pick")],
            longest=longest,
            **columns,
            **spec,
        )
        return out, found

    (got, picks), (want, alone) = of(*order), of(0)
    assert got["mismatching_records"] == []
    assert got["start"].tolist() == want["start"].tolist()
    for a, b in zip(got["data"], want["data"], strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(alone["peak"]) > 0
    for name in ("start", "end", "peak", "peak_value"):
        np.testing.assert_array_equal(picks[name], alone[name])


def test_addresses_are_data_addresses():
    x = np.arange(4.0)[1:]
    assert address(x) == _data_address(x)


def test_inputs_are_not_copied():
    args = {**stream(), **SPEC}
    out = _ml.annotate(NET, **args, _debug_input_addresses=True)
    seen = out["_input_addresses"]
    for i, x in enumerate(args["traces"]):
        assert seen[f"traces[{i}]"] == _data_address(x)
    for key in ("sampling_rate", "start", "dtype", "calib"):
        assert seen[key] == _data_address(args[key]), key
    assert "trace_channel[0].data" in seen
    assert "_input_addresses" not in annotate()
    ann = annotate()
    rules = [(1, 0.3, "pick"), (2, 0.3, "detection")]
    out = _ml.classify_annotations(
        ann["label"],
        ann["start"],
        ann["sampling_rate"],
        ann["data"],
        rules,
        _debug_input_addresses=True,
    )
    seen = out["_input_addresses"]
    assert seen["label"] == _data_address(ann["label"])
    assert seen["data[1]"] == address(ann["data"][1])
    x = np.zeros((1, 3, 3001), dtype=np.float32)
    kw = dict(component_order="ZNE", norm="std", norm_axes="channel", taper=False)
    out = _ml.predict(NET, x, **kw, _debug_input_addresses=True)
    assert out["_input_addresses"] == {"windows": address(x)}
    assert moved(out["prediction"])


def test_classify_annotations():
    data = np.array([0.0, 0.2, 0.5, 0.9, 0.4, 0.1, 0.0], dtype=np.float32)
    out = _ml.classify_annotations(
        np.array([1]),
        np.array([T0]),
        np.array([10.0]),
        [data],
        [(1, 0.3, "pick"), (1, 0.3, "detection"), (0, 0.3, "pick")],
    )
    assert out["rule"].tolist() == [0, 1]
    assert out["start"].tolist() == [T0 + 200_000_000] * 2
    assert out["end"].tolist() == [T0 + 400_000_000] * 2
    assert out["peak"].tolist() == [T0 + 300_000_000, T0 + 200_000_000]
    assert out["peak_value"].dtype == np.float32
    assert all(moved(out[k]) for k in ("trace", "rule", "start", "end", "peak"))
    strided = np.repeat(data, 2)[::2]
    again = _ml.classify_annotations(
        np.array([1]), np.array([T0]), np.array([10.0]), [strided], [(1, 0.3, "pick")]
    )
    assert again["peak"].tolist() == [T0 + 300_000_000]


def test_strided_traces_are_copied_and_give_the_same_annotations():
    base = stream()
    wide = [np.repeat(x, 2)[::2] for x in base["traces"]]
    a = annotate()
    b = annotate(traces=wide)
    for x, y in zip(a["data"], b["data"], strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (dict(norm="rms"), "norm must be"),
        (dict(norm_axes="all"), "norm_axes must be"),
        (dict(stacking="mean"), "stacking"),
        (dict(component_order="ZZE"), "component_order"),
        (dict(in_samples=-1), "in_samples"),
        (dict(batch_size=0), "batch_size"),
        (dict(blinding=(-1, 0)), "blinding"),
        (dict(overlap=3001.0), "overlap"),
        (dict(filter=(1.0, 45.0, -2, True)), "corners"),
        (dict(filter=(45.0, 1.0, 2, True)), "filter"),
        (dict(model_sampling_rate=0.0), "sampling_rate"),
        (dict(start=np.zeros(2, dtype=np.int64)), "start has 2"),
        (dict(dtype=np.zeros(2, dtype=np.int64)), "dtype has 2"),
        (dict(dtype=np.full(3, 2**40)), "type number"),
        (dict(calib=np.ones(4)), "calib has 4"),
        (dict(sampling_rate=np.ones(2)), "sampling_rate has 2"),
        (dict(trace_station=["A", "A"]), "trace_station has 2"),
        (dict(trace_station=["A", None, "A"]), "missing"),
        (dict(sampling_rate=np.array([100.0, 0.0, 100.0])), "sampling rate"),
        (dict(in_samples=1000, overlap=500), "the network takes"),
    ],
)
def test_annotate_checks_its_input(changes, match):
    with pytest.raises(ValueError, match=match):
        annotate(**changes)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda: _ml.classify_annotations(
                np.array([-1]), np.array([0]), np.array([1.0]), [np.zeros(3, "f4")], []
            ),
            "label",
        ),
        (
            lambda: _ml.classify_annotations(
                np.array([0]), np.array([0]), np.array([1.0]), [], []
            ),
            "label has 1",
        ),
        (
            lambda: _ml.classify_annotations(
                np.array([0]),
                np.array([0]),
                np.array([1.0]),
                [np.zeros(3, "f4")],
                [(0, 0.3, "onset")],
            ),
            "kind",
        ),
        (
            lambda: _ml.classify_annotations(
                np.array([0]),
                np.array([0]),
                np.array([1.0]),
                [np.zeros(3, "f4")],
                [(-1, 0.3, "pick")],
            ),
            "label",
        ),
        (
            lambda: _ml.classify_annotations(
                np.array([0]),
                np.array([0]),
                np.array([1.0]),
                [np.zeros(3, "f4")],
                [(0, -0.3, "pick")],
            ),
            "threshold",
        ),
        (
            lambda: _ml.predict(
                NET,
                np.zeros((1, 3, 10), "f4"),
                component_order="ZNE",
                norm="std",
                norm_axes="channel",
                taper=False,
            ),
            "windows must be",
        ),
        (  # broadcast: limited before anything is copied
            lambda: _ml.classify_annotations(
                np.array([0]),
                np.array([0]),
                np.array([1.0]),
                [np.broadcast_to(np.float32(0), (2**31 + 1,))],
                [(0, 0.3, "pick")],
            ),
            "samples of strided data",
        ),
        (
            lambda: _ml.predict(
                NET,
                np.broadcast_to(np.float32(0), (300_000, 3, 3001)),
                component_order="ZNE",
                norm="std",
                norm_axes="channel",
                taper=False,
            ),
            "samples of windows",
        ),
    ],
)
def test_classify_and_predict_check_their_input(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def pick(read=None, **changes):
    """`_ml.pick()` of `stream()`, with the arguments of the reads."""
    args = {**stream(n=20_000), **SPEC, "longest": 30_000, **changes}
    data = args.pop("traces")
    del args["calib"]
    asked = []

    def plain(trace, first, count, again):
        assert again.dtype == bool and len(again) == len(trace)
        asked.append((trace, first, count))
        parts = zip(trace, first, count, strict=True)
        return [data[k][a : a + n] for k, a, n in parts]

    args.setdefault("rules", [(0, 0.2, "pick"), (1, 0.2, "detection")])
    args.setdefault("npts", np.array([len(x) for x in data]))
    return _ml.pick(NET, read or plain, **args), asked


def test_pick_asks_for_its_samples():
    out, asked = pick()
    assert len(asked) > 2
    for columns in asked:
        assert all(c.dtype == np.int64 and len(c) == 3 for c in columns)
        assert columns[2].sum() <= 30_000
    whole, once = pick(longest=10**9)
    assert len(once) == 1
    order = [np.lexsort((x["start"], x["rule"])) for x in (out, whole)]
    assert len(out["rule"])
    for name in ("rule", "start", "end", "peak", "peak_value"):
        np.testing.assert_array_equal(out[name][order[0]], whole[name][order[1]])
    assert out["station"].to_pylist() == ["A"] * len(out["rule"])
    assert out["short_fragments"] is False and out["both_horizontals"] == []


def test_shares_say_what_is_annotated():
    """Of two instruments, one of which has a gap, and one alone."""
    args = dict(
        sampling_rate=np.full(5, 100.0),
        start=T0 + np.array([0, 20_000, 0, 0, 0], dtype=np.int64) * 10**7,
        trace_network=["XX"] * 5,
        trace_station=["A"] * 4 + ["B"],
        trace_location=[""] * 5,
        trace_channel=["HHZ", "HHZ", "ENZ", "ELZ", "HHZ"],
        dtype=np.full(5, 12, dtype=np.int64),
    )
    npts = np.array([18_000, 20_000, 40_000, 30_000, 9])
    spec = SPEC | {"blinding": (250, 250)}
    found = _ml.shares(npts=npts, **args, **spec)
    assert found["read"].tolist() == [True, True, False, True, True]
    alone, chosen = [370, 370, 395, 295, np.nan], [370, 370, 0, 25, np.nan]
    np.testing.assert_allclose(found["alone"], alone)
    np.testing.assert_allclose(found["chosen"], chosen)
    traces = [np.random.default_rng(k).standard_normal(n) for k, n in enumerate(npts)]
    out = _ml.annotate(NET, traces, calib=np.ones(5), **args, **spec)
    seconds = dict.fromkeys(["HH", "EL"], 0.0)
    of = zip(out["instrument"].to_pylist(), out["label"], out["data"], strict=True)
    for code, label, data in of:
        seconds[code] += len(data) / 100 * (label == 0)
    assert seconds == pytest.approx({"HH": 370, "EL": 25})
    # The clock of HH was slow: the gap was a hundredth longer than it says.
    counted = args["start"] - T0
    ends = counted + npts * 10**7
    when = [np.where(np.arange(5) < 2, t + t // 100, t) + T0 for t in (counted, ends)]
    found = _ml.shares(npts=npts, recorded=tuple(when), **args, **spec)
    np.testing.assert_allclose(found["chosen"][3], 25.25)
    for changes, match in [
        (dict(npts=npts[:2]), "npts"),
        (dict(npts=-npts), r"npts\[0\]"),
        (dict(in_samples=0), "in_samples"),
        (dict(sampling_rate=np.full(5, np.nan)), "sampling rate"),
        (dict(recorded=(when[0], when[1][:2])), "recorded"),
    ]:
        with pytest.raises(ValueError, match=match):
            _ml.shares(**{"npts": npts, **args, **spec, **changes})


def test_pick_checks_what_is_read():
    x = np.zeros(20_000)
    for read, match in [
        (lambda k, a, n, _: [x], "3 pieces of traces were asked for, not 1"),
        (lambda k, a, n, _: [x[: n[0] - 1]] * 3, r"samples of trace \d were asked for"),
        (lambda k, a, n, _: [x[: n[0]].astype("f4")] * 3, "float64"),
    ]:
        with pytest.raises(ValueError, match=match):
            pick(read)
    with pytest.raises(ZeroDivisionError):  # (as any error of the reader)
        pick(lambda k, a, n, _: 1 / 0)
    for changes, match in [
        (dict(longest=-1), "longest"),
        (dict(rules=[(0, -0.2, "pick")]), "threshold"),
        (dict(rules=[(0, 0.2, "peak")]), "kind"),
        (dict(npts=np.array([1, 2])), "npts"),
        (dict(dtype=np.full(3, 2**40)), "type number"),
        (dict(npts=np.array([1, -2, 3])), r"npts\[1\]"),
        (dict(trace_station=["A", "A"]), "trace_station has 2"),
        (dict(sampling_rate=np.array([100.0, 0.0, 100.0])), "sampling rate"),
    ]:
        with pytest.raises(ValueError, match=match):
            pick(**changes)


FUZZ = settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)

values = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True, width=64),
    st.floats(-1e3, 1e3),
)


#: Values put into otherwise normal data: NaN, infinities, the huge.
SPECIAL = st.sampled_from([np.nan, np.inf, -np.inf, 1e300, -1e30, 0.0])


def probabilities(arrays) -> bool:
    """Every value NaN or a probability."""
    return all(np.all(np.isnan(a) | ((a >= 0) & (a <= 1))) for a in arrays)


@FUZZ
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["HHZ", "HHN", "HHE", "HH1", "BHZ", ""]),
            st.integers(-3000, 3000),  # start, in 10 ms: gaps and overlaps
            st.sampled_from(
                [100.0, 100.0, 50.0, 40.0, 200.0, 33.3, 1e-300, 0.0, np.nan]
            ),
            st.integers(0, 9000),  # samples: up to three PhaseNet windows
            st.lists(st.tuples(st.integers(0, 8999), SPECIAL), max_size=3),
        ),
        max_size=5,
    ),
    st.sampled_from(["std", "peak"]),
    st.booleans(),
    st.integers(0, 2**32 - 1),
)
def test_fuzz_annotate(traces, norm, strict, seed):
    """Streams of windows, gaps, overlaps and odd values: probabilities (or
    NaN) or a ValueError; nothing else."""
    rng = np.random.default_rng(seed)
    data = []
    for *_, samples, specials in traces:
        x = rng.standard_normal(samples)
        for i, v in specials:
            if i < samples:
                x[i] = v
        data.append(x)
    n = len(traces)
    args = dict(
        traces=data,
        sampling_rate=np.array([t[2] for t in traces], dtype=np.float64),
        start=np.array([T0 + t[1] * 10**7 for t in traces], dtype=np.int64),
        trace_network=["XX"] * n,
        trace_station=["A"] * n,
        trace_location=[""] * n,
        trace_channel=[t[0] for t in traces],
        dtype=np.full(n, 12, dtype=np.int64),
        calib=np.ones(n),
    )
    spec = {**SPEC, "norm": norm, "strict": strict}
    try:
        out = _ml.annotate(NET, **args, **spec)
    except ValueError:
        return
    assert len(out["data"]) == len(out["label"])
    assert probabilities(out["data"])


@functools.cache
def eqt():
    return _ml.Network("eqtransformer", *weights("eqtransformer"))


@FUZZ
@given(
    st.sampled_from(["phasenet", "eqtransformer"]),
    st.integers(1, 3),
    st.sampled_from(["std", "peak"]),
    st.lists(
        st.tuples(st.integers(0, 2), st.integers(0, 2), st.integers(0, 5999), SPECIAL),
        max_size=4,
    ),
    st.integers(0, 2**32 - 1),
)
def test_fuzz_predict(model, n, norm, specials, seed):
    """Windows with NaN, infinities and huge values: a window with a value
    that is not finite (or a normalisation that makes one) is NaN
    throughout, as in PyTorch; every other is probabilities."""
    net = NET if model == "phasenet" else eqt()
    x = (
        np.random.default_rng(seed)
        .standard_normal((n, 3, net.samples))
        .astype(np.float32)
    )
    for w, c, i, v in specials:
        with np.errstate(over="ignore"):
            x[w % n, c, i % net.samples] = v
    eq = model == "eqtransformer"
    y = _ml.predict(
        net,
        x,
        component_order="ZNE",
        norm=norm,
        norm_axes="window" if eq else "channel",
        taper=eq,
    )["prediction"]
    assert y.shape == (n, net.classes, net.samples)
    for w in range(n):
        if np.isfinite(x[w]).all():
            assert probabilities([y[w]]) and not np.isnan(y[w]).any()
        else:
            assert np.isnan(y[w]).all()


def test_classify_reads_contiguous_data_of_any_size():
    # 1025 traces of 2**21 samples (one array, read in place): more samples
    # than MAX_SAMPLES in all, as a day of EQTransformer for 83 stations
    one = np.zeros(2**21, dtype=np.float32)
    n = 1025
    found = _ml.classify_annotations(
        np.zeros(n, dtype=np.int64),
        np.full(n, T0, dtype=np.int64),
        np.full(n, 100.0),
        [one] * n,
        [(0, 0.5, "pick")],
    )
    assert len(found["trace"]) == 0


@FUZZ
@given(
    st.lists(st.lists(values, max_size=60), max_size=3),
    st.sampled_from([10.0, 1e-300, 1e300, 0.0, -1.0, np.nan]),
    st.floats(allow_nan=True, allow_infinity=True),
)
def test_fuzz_classify(data, rate, threshold):
    n = len(data)
    with contextlib.suppress(ValueError), np.errstate(over="ignore"):
        _ml.classify_annotations(
            np.zeros(n, dtype=np.int64),
            np.full(n, T0, dtype=np.int64),
            np.full(n, rate),
            [np.array(d, dtype=np.float64).astype(np.float32) for d in data],
            [(0, threshold, "pick"), (0, threshold, "detection")],
        )


SCRIPT = """
import pickle, sys
import numpy as np
from test_ml_bindings import NET, annotate, stream
out = [
    annotate(**stream(n=20000, seed=s), batch_size=b) for s in range(3) for b in (1, 64)
]
sys.stdout.buffer.write(pickle.dumps([[d.tolist() for d in o["data"]] for o in out]))
"""


HERE = os.path.dirname(os.path.abspath(__file__))
PATH = [HERE, os.path.dirname(HERE)]


def test_thread_count_and_batch_size_do_not_change_results():
    one, _ = run_with_threads(SCRIPT, path=PATH)
    assert one[0] == one[1]


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        f"import sys\nsys.path[:0] = {PATH!r}\n"
        "from test_ml_bindings import annotate, stream\n"
        "annotate(**stream(n=30000))\n",
        threads=3,
    )
